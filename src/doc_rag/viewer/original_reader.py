"""Direct original-file reader for doc-rag Lens (reads source files without `.temp` Markdown)."""

from __future__ import annotations

import base64
import csv
import io
import logging
import shutil
import subprocess
import tempfile
from datetime import date, datetime, time as dt_time
from pathlib import Path
from typing import Any

import pymupdf
from docx import Document as DocxDocumentFactory
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from openpyxl import load_workbook
from openpyxl.utils import get_column_letter
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE

logger = logging.getLogger(__name__)

TEXT_EXTENSIONS = {
    ".md",
    ".markdown",
    ".txt",
    ".csv",
    ".tsv",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".ini",
    ".cfg",
    ".xml",
    ".html",
    ".htm",
    ".py",
    ".js",
    ".ts",
    ".jsx",
    ".tsx",
    ".css",
    ".sql",
    ".sh",
    ".ps1",
    ".bat",
    ".log",
    ".rst",
    "",
}

IMAGE_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".gif",
    ".svg",
    ".bmp",
}

_RASTER_MIME_BY_EXT = {
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "webp": "image/webp",
    "gif": "image/gif",
    "bmp": "image/bmp",
    "svg": "image/svg+xml",
}

_MAX_EMBED_IMAGE_BYTES = 2 * 1024 * 1024  # 2 MB per inline embedded image
_MAX_EMBED_IMAGES_PER_DOC = 30
_MAX_TEXT_PREVIEW_BYTES = 4 * 1024 * 1024  # 4 MB safety guard for giant text logs
_MAX_SHEET_ROWS = 500
_MAX_SHEET_COLS = 50


def _to_data_uri(img_bytes: bytes, ext_or_ct: str) -> str | None:
    """Convert small raster/svg bytes into a safe data URI for inline rendering."""
    if not img_bytes or len(img_bytes) > _MAX_EMBED_IMAGE_BYTES:
        return None
    raw = (ext_or_ct or "").strip().lower()
    if "/" in raw:
        mime = raw
        if mime not in _RASTER_MIME_BY_EXT.values():
            return None
    else:
        ext = raw.lstrip(".")
        mime = _RASTER_MIME_BY_EXT.get(ext, "")
        if not mime:
            return None
    b64 = base64.b64encode(img_bytes).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _format_excel_value(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, bool):
        return "TRUE" if val else "FALSE"
    if isinstance(val, datetime):
        if val.hour == 0 and val.minute == 0 and val.second == 0:
            return val.strftime("%Y-%m-%d")
        return val.strftime("%Y-%m-%d %H:%M")
    if isinstance(val, date):
        return val.isoformat()
    if isinstance(val, dt_time):
        return val.strftime("%H:%M:%S")
    if isinstance(val, float):
        if val.is_integer():
            return str(int(val))
        return f"{val:.6g}"
    return str(val)


def _read_pdf_original(source_path: Path, doc_id: int) -> dict[str, Any]:
    page_count = 0
    try:
        with pymupdf.open(str(source_path)) as pdf:
            page_count = len(pdf)
    except Exception as exc:
        logger.warning("Failed inspecting PDF page count for %s: %s", source_path.name, exc)
    return {
        "viewer_type": "pdf",
        "raw_url": f"/api/documents/{doc_id}/raw",
        "page_count": page_count,
    }


def _read_image_original(source_path: Path, doc_id: int) -> dict[str, Any]:
    return {
        "viewer_type": "image",
        "raw_url": f"/api/documents/{doc_id}/raw",
        "file_ext": source_path.suffix.lower(),
    }


def _read_text_original(source_path: Path) -> dict[str, Any]:
    file_size = source_path.stat().st_size
    truncated = file_size > _MAX_TEXT_PREVIEW_BYTES
    with source_path.open("rb") as f:
        raw_bytes = f.read(_MAX_TEXT_PREVIEW_BYTES)

    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        text = raw_bytes.decode("latin-1", errors="replace")

    ext = source_path.suffix.lower()
    payload: dict[str, Any] = {
        "viewer_type": "text",
        "text": text,
        "file_ext": ext,
        "total_lines": text.count("\n") + 1 if text else 0,
        "truncated": truncated,
        "is_markdown": ext in {".md", ".markdown"},
        "is_csv": ext in {".csv", ".tsv"},
    }

    if ext in {".csv", ".tsv"} and text:
        delim = "\t" if ext == ".tsv" else ","
        try:
            reader = csv.reader(io.StringIO(text), delimiter=delim)
            rows: list[list[str]] = []
            csv_truncated = False
            for idx, row in enumerate(reader):
                if idx >= _MAX_SHEET_ROWS:
                    csv_truncated = True
                    break
                rows.append(row[:_MAX_SHEET_COLS])
            payload["csv_rows"] = rows
            payload["csv_truncated"] = csv_truncated
        except Exception:
            pass

    return payload


def _read_xlsx_original(source_path: Path, *, converted_from: str | None = None) -> dict[str, Any]:
    wb = load_workbook(filename=str(source_path), data_only=True)
    sheets_out: list[dict[str, Any]] = []
    embedded_count = 0

    try:
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            max_r = ws.max_row or 0
            max_c = ws.max_column or 0

            # Build merged-cell map: (row, col) -> (colspan, rowspan) or skipped set
            merge_spans: dict[tuple[int, int], tuple[int, int]] = {}
            merge_covered: set[tuple[int, int]] = set()
            for mrange in ws.merged_cells.ranges:
                min_c, min_r, end_c, end_r = mrange.bounds
                merge_spans[(min_r, min_c)] = (end_c - min_c + 1, end_r - min_r + 1)
                for rr in range(min_r, end_r + 1):
                    for cc in range(min_c, end_c + 1):
                        if (rr, cc) != (min_r, min_c):
                            merge_covered.add((rr, cc))

            read_rows = min(max_r, _MAX_SHEET_ROWS)
            read_cols = min(max_c, _MAX_SHEET_COLS)

            # Determine tight bounding box of non-empty content (respecting merges)
            last_used_row = 0
            last_used_col = 0
            raw_grid: list[list[Any]] = []
            for r_idx in range(1, read_rows + 1):
                row_vals = [ws.cell(r_idx, c_idx).value for c_idx in range(1, read_cols + 1)]
                raw_grid.append(row_vals)
                for c_idx, val in enumerate(row_vals, start=1):
                    if val is not None and str(val).strip() != "":
                        last_used_row = max(last_used_row, r_idx)
                        last_used_col = max(last_used_col, c_idx)
                    elif (r_idx, c_idx) in merge_spans:
                        cs, rs = merge_spans[(r_idx, c_idx)]
                        last_used_row = max(last_used_row, min(read_rows, r_idx + rs - 1))
                        last_used_col = max(last_used_col, min(read_cols, c_idx + cs - 1))

            rows_out: list[dict[str, Any]] = []
            for r_idx in range(1, last_used_row + 1):
                cells_out: list[dict[str, Any]] = []
                row_vals = raw_grid[r_idx - 1]
                for c_idx in range(1, last_used_col + 1):
                    if (r_idx, c_idx) in merge_covered:
                        continue
                    raw_val = row_vals[c_idx - 1]
                    cell_obj: dict[str, Any] = {
                        "v": _format_excel_value(raw_val),
                        "c": c_idx,
                    }
                    if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
                        cell_obj["num"] = True
                    if (r_idx, c_idx) in merge_spans:
                        cs, rs = merge_spans[(r_idx, c_idx)]
                        cs = min(cs, last_used_col - c_idx + 1)
                        rs = min(rs, last_used_row - r_idx + 1)
                        if cs > 1:
                            cell_obj["cs"] = cs
                        if rs > 1:
                            cell_obj["rs"] = rs
                    cells_out.append(cell_obj)
                rows_out.append({"r": r_idx, "cells": cells_out})

            # Extract embedded images in worksheet (if any)
            sheet_images: list[str] = []
            for xl_img in getattr(ws, "_images", []) or []:
                if embedded_count >= _MAX_EMBED_IMAGES_PER_DOC:
                    break
                try:
                    img_bytes = xl_img._data()
                    fmt = getattr(xl_img, "format", "png") or "png"
                    uri = _to_data_uri(img_bytes, str(fmt))
                    if uri:
                        sheet_images.append(uri)
                        embedded_count += 1
                except Exception:
                    pass

            col_headers = [get_column_letter(i) for i in range(1, last_used_col + 1)]
            sheets_out.append(
                {
                    "name": sheet_name,
                    "total_rows": max_r,
                    "total_cols": max_c,
                    "shown_rows": last_used_row,
                    "shown_cols": last_used_col,
                    "col_headers": col_headers,
                    "truncated_rows": max_r > _MAX_SHEET_ROWS,
                    "truncated_cols": max_c > _MAX_SHEET_COLS,
                    "rows": rows_out,
                    "images": sheet_images,
                }
            )
    finally:
        wb.close()

    res: dict[str, Any] = {
        "viewer_type": "spreadsheet",
        "sheets": sheets_out,
    }
    if converted_from:
        res["converted_from"] = converted_from
    return res


def _read_xls_original(source_path: Path) -> dict[str, Any]:
    try:
        import xlrd  # type: ignore[import-not-found]
    except ImportError:
        # Try LibreOffice conversion to .xlsx if available
        soffice = shutil.which("soffice") or shutil.which("libreoffice")
        if soffice:
            with tempfile.TemporaryDirectory(prefix="doc_rag_lens_xls_") as tmp:
                tmp_dir = Path(tmp)
                res = subprocess.run(
                    [soffice, "--headless", "--convert-to", "xlsx", "--outdir", str(tmp_dir), str(source_path)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                converted = tmp_dir / f"{source_path.stem}.xlsx"
                if res.returncode == 0 and converted.is_file():
                    return _read_xlsx_original(converted, converted_from=".xls")
        return {
            "viewer_type": "binary",
            "reason": "Legacy .xls preview requires `xlrd` or LibreOffice (`soffice`).",
        }

    book = xlrd.open_workbook(str(source_path))
    sheets_out: list[dict[str, Any]] = []
    for sheet in book.sheets():
        max_r = sheet.nrows
        max_c = sheet.ncols
        read_rows = min(max_r, _MAX_SHEET_ROWS)
        read_cols = min(max_c, _MAX_SHEET_COLS)
        rows_out: list[dict[str, Any]] = []
        for r_idx in range(read_rows):
            cells = []
            for c_idx in range(read_cols):
                val = sheet.cell_value(r_idx, c_idx)
                cell_obj: dict[str, Any] = {"v": _format_excel_value(val), "c": c_idx + 1}
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    cell_obj["num"] = True
                cells.append(cell_obj)
            rows_out.append({"r": r_idx + 1, "cells": cells})
        sheets_out.append(
            {
                "name": sheet.name,
                "total_rows": max_r,
                "total_cols": max_c,
                "shown_rows": read_rows,
                "shown_cols": read_cols,
                "col_headers": [get_column_letter(i) for i in range(1, read_cols + 1)],
                "truncated_rows": max_r > _MAX_SHEET_ROWS,
                "truncated_cols": max_c > _MAX_SHEET_COLS,
                "rows": rows_out,
                "images": [],
            }
        )
    return {
        "viewer_type": "spreadsheet",
        "sheets": sheets_out,
    }


def _docx_heading_level(style_name: str | None) -> int | None:
    if not style_name:
        return None
    lower = style_name.lower()
    if lower.startswith("heading"):
        for part in lower.split()[1:]:
            if part.isdigit():
                return max(1, min(6, int(part)))
        return 1
    if lower == "title":
        return 1
    if lower == "subtitle":
        return 2
    return None


def _docx_is_list_para(paragraph: Paragraph) -> str | None:
    style_name = (paragraph.style.name if paragraph.style else "") or ""
    lower = style_name.lower()
    if "list bullet" in lower or "bullet" in lower:
        return "bullet"
    if "list number" in lower or "number" in lower:
        return "number"
    ppr = paragraph._p.find("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}pPr")
    if ppr is not None:
        numpr = ppr.find("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}numPr")
        if numpr is not None:
            return "bullet"
    return None


def _extract_docx_runs(paragraph: Paragraph) -> list[dict[str, Any]]:
    runs_out: list[dict[str, Any]] = []
    for run in paragraph.runs:
        txt = run.text
        if not txt:
            continue
        item: dict[str, Any] = {"t": txt}
        if run.bold:
            item["b"] = True
        if run.italic:
            item["i"] = True
        if run.underline:
            item["u"] = True
        if run.font and run.font.strike:
            item["s"] = True
        if run.font and run.font.name and any(
            k in run.font.name.lower() for k in ("mono", "courier", "consolas", "menlo")
        ):
            item["code"] = True
        runs_out.append(item)
    if not runs_out and paragraph.text:
        runs_out.append({"t": paragraph.text})
    return runs_out


def _extract_docx_paragraph_images(
    paragraph: Paragraph,
    doc: Any,
    remaining_budget: int,
) -> list[str]:
    if remaining_budget <= 0:
        return []
    uris: list[str] = []
    seen: set[str] = set()
    for blip in paragraph._p.xpath(".//*[local-name()='blip']"):
        if len(uris) >= remaining_budget:
            break
        for attr_name, attr_val in blip.attrib.items():
            if attr_name.endswith("embed") and attr_val and attr_val not in seen:
                seen.add(attr_val)
                rel = doc.part.rels.get(attr_val)
                if rel is None or getattr(rel, "is_external", False):
                    continue
                try:
                    blob = rel.target_part.blob
                    ct = getattr(rel.target_part, "content_type", "")
                    uri = _to_data_uri(blob, ct)
                    if uri:
                        uris.append(uri)
                except Exception:
                    pass
    return uris


def _extract_docx_table(table: Table) -> dict[str, Any]:
    """Extract a DOCX table preserving horizontal gridSpan and vertical vMerge."""
    ns_w = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    tr_list = table._tbl.findall(f"{ns_w}tr")
    grid_rows: list[list[dict[str, Any]]] = []

    # Track vertical merges per logical column index -> reference to originating cell dict
    vmerge_anchors: dict[int, dict[str, Any]] = {}

    for tr in tr_list:
        row_cells: list[dict[str, Any]] = []
        col_cursor = 0
        for tc in tr.findall(f"{ns_w}tc"):
            tc_pr = tc.find(f"{ns_w}tcPr")
            colspan = 1
            vmerge_val: str | None = None
            has_vmerge = False
            if tc_pr is not None:
                gs = tc_pr.find(f"{ns_w}gridSpan")
                if gs is not None:
                    val = gs.get(f"{ns_w}val")
                    if val and val.isdigit():
                        colspan = max(1, int(val))
                vm = tc_pr.find(f"{ns_w}vMerge")
                if vm is not None:
                    has_vmerge = True
                    vmerge_val = vm.get(f"{ns_w}val")  # 'restart' or None (continue)

            # Extract cell paragraph texts
            p_texts = []
            for p_el in tc.findall(f"{ns_w}p"):
                txt = "".join(t.text or "" for t in p_el.iter(f"{ns_w}t")).strip()
                if txt:
                    p_texts.append(txt)
            cell_text = "\n".join(p_texts)

            if has_vmerge and vmerge_val != "restart":
                # Continuation of vertical merge above
                anchor = vmerge_anchors.get(col_cursor)
                if anchor is not None:
                    anchor["rs"] = anchor.get("rs", 1) + 1
                    if cell_text and cell_text not in anchor["text"]:
                        anchor["text"] = f"{anchor['text']}\n{cell_text}".strip()
            else:
                cell_dict: dict[str, Any] = {"text": cell_text}
                if colspan > 1:
                    cell_dict["cs"] = colspan
                row_cells.append(cell_dict)
                if has_vmerge and vmerge_val == "restart":
                    for cc in range(col_cursor, col_cursor + colspan):
                        vmerge_anchors[cc] = cell_dict
                else:
                    for cc in range(col_cursor, col_cursor + colspan):
                        vmerge_anchors.pop(cc, None)

            col_cursor += colspan

        grid_rows.append(row_cells)

    return {"type": "table", "rows": grid_rows}


def _read_docx_original(source_path: Path, *, converted_from: str | None = None) -> dict[str, Any]:
    doc = DocxDocumentFactory(str(source_path))
    blocks: list[dict[str, Any]] = []
    image_count = 0

    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, doc)
            imgs = _extract_docx_paragraph_images(
                para, doc, _MAX_EMBED_IMAGES_PER_DOC - image_count
            )
            image_count += len(imgs)

            text = para.text.strip()
            if text:
                style_name = para.style.name if para.style else ""
                h_lvl = _docx_heading_level(style_name)
                runs = _extract_docx_runs(para)
                if h_lvl is not None:
                    blocks.append(
                        {
                            "type": "heading",
                            "level": h_lvl,
                            "text": text,
                            "runs": runs,
                        }
                    )
                else:
                    list_kind = _docx_is_list_para(para)
                    blocks.append(
                        {
                            "type": "list_item" if list_kind else "paragraph",
                            "list_kind": list_kind,
                            "text": text,
                            "runs": runs,
                        }
                    )
            for uri in imgs:
                blocks.append({"type": "image", "src": uri})
        elif isinstance(child, CT_Tbl):
            tbl = Table(child, doc)
            blocks.append(_extract_docx_table(tbl))

    res: dict[str, Any] = {
        "viewer_type": "docx",
        "blocks": blocks,
    }
    if converted_from:
        res["converted_from"] = converted_from
    return res


def _read_doc_legacy_original(source_path: Path) -> dict[str, Any]:
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if soffice:
        with tempfile.TemporaryDirectory(prefix="doc_rag_lens_doc_") as tmp:
            tmp_dir = Path(tmp)
            res = subprocess.run(
                [soffice, "--headless", "--convert-to", "docx", "--outdir", str(tmp_dir), str(source_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            converted = tmp_dir / f"{source_path.stem}.docx"
            if res.returncode == 0 and converted.is_file():
                return _read_docx_original(converted, converted_from=".doc")

    antiword = shutil.which("antiword")
    if antiword:
        res = subprocess.run([antiword, str(source_path)], capture_output=True, text=True, check=False)
        if res.returncode == 0 and res.stdout.strip():
            return {
                "viewer_type": "text",
                "text": res.stdout,
                "file_ext": ".doc",
                "total_lines": res.stdout.count("\n") + 1,
                "truncated": False,
                "is_markdown": False,
                "is_csv": False,
                "converted_from": ".doc (antiword)",
            }

    return {
        "viewer_type": "binary",
        "reason": "Legacy .doc preview requires LibreOffice (`soffice`) or `antiword`.",
    }


def _iter_pptx_shapes(shapes: Any):
    for shape in shapes:
        if getattr(shape, "shape_type", None) == MSO_SHAPE_TYPE.GROUP:
            yield from _iter_pptx_shapes(shape.shapes)
        else:
            yield shape


def _read_pptx_original(source_path: Path, *, converted_from: str | None = None) -> dict[str, Any]:
    prs = Presentation(str(source_path))
    width_emu = int(prs.slide_width or 9144000)
    height_emu = int(prs.slide_height or 5143500)
    aspect_ratio = round(width_emu / max(1, height_emu), 3)

    slides_out: list[dict[str, Any]] = []
    image_count = 0

    for idx, slide in enumerate(prs.slides, start=1):
        title_text = ""
        try:
            if slide.shapes.title and slide.shapes.title.has_text_frame:
                title_text = " ".join(slide.shapes.title.text_frame.text.split())
        except Exception:
            pass

        items: list[dict[str, Any]] = []
        title_shape_id = getattr(slide.shapes.title, "shape_id", None) if slide.shapes.title else None

        for shape in _iter_pptx_shapes(slide.shapes):
            if title_shape_id is not None and getattr(shape, "shape_id", None) == title_shape_id:
                continue

            if getattr(shape, "has_table", False):
                rows = [
                    [cell.text.strip() for cell in row.cells]
                    for row in shape.table.rows
                ]
                if any(any(c for c in r) for r in rows):
                    items.append({"type": "table", "rows": rows})
                continue

            if getattr(shape, "has_chart", False):
                chart = shape.chart
                chart_title = ""
                try:
                    if getattr(chart, "has_title", False) and chart.chart_title.has_text_frame:
                        chart_title = " ".join(chart.chart_title.text_frame.text.split())
                except Exception:
                    pass
                chart_rows: list[list[str]] = []
                try:
                    plots = list(getattr(chart, "plots", []) or [])
                    if plots:
                        plot = plots[0]
                        categories = [str(c) for c in (getattr(plot, "categories", []) or [])]
                        series_list = list(getattr(plot, "series", []) or [])
                        if series_list:
                            headers = ["Category"] + [
                                str(getattr(s, "name", "") or f"Series {i}")
                                for i, s in enumerate(series_list, 1)
                            ]
                            max_len = max(
                                len(categories),
                                max((len(getattr(s, "values", []) or []) for s in series_list), default=0),
                            )
                            chart_rows.append(headers)
                            for ci in range(max_len):
                                cat = categories[ci] if ci < len(categories) else str(ci + 1)
                                row = [cat]
                                for s in series_list:
                                    s_vals = list(getattr(s, "values", []) or [])
                                    v = s_vals[ci] if ci < len(s_vals) else ""
                                    row.append("" if v is None else str(v))
                                chart_rows.append(row)
                except Exception:
                    pass
                if chart_title or chart_rows:
                    items.append({"type": "chart", "title": chart_title, "rows": chart_rows})
                continue

            if getattr(shape, "shape_type", None) == MSO_SHAPE_TYPE.PICTURE:
                if image_count < _MAX_EMBED_IMAGES_PER_DOC:
                    try:
                        img = shape.image
                        uri = _to_data_uri(img.blob, img.ext or img.content_type)
                        if uri:
                            items.append({"type": "image", "src": uri})
                            image_count += 1
                    except Exception:
                        pass
                continue

            if getattr(shape, "has_text_frame", False):
                paras: list[dict[str, Any]] = []
                for para in shape.text_frame.paragraphs:
                    txt = " ".join(para.text.split())
                    if not txt:
                        continue
                    paras.append(
                        {
                            "text": txt,
                            "level": int(getattr(para, "level", 0) or 0),
                        }
                    )
                if paras:
                    items.append({"type": "text", "paragraphs": paras})

        notes_text = ""
        try:
            if getattr(slide, "has_notes_slide", False) and slide.notes_slide and slide.notes_slide.notes_text_frame:
                notes_text = slide.notes_slide.notes_text_frame.text.strip()
        except Exception:
            pass

        slides_out.append(
            {
                "number": idx,
                "title": title_text,
                "items": items,
                "notes": notes_text,
            }
        )

    res: dict[str, Any] = {
        "viewer_type": "slides",
        "aspect_ratio": aspect_ratio,
        "slide_count": len(slides_out),
        "slides": slides_out,
    }
    if converted_from:
        res["converted_from"] = converted_from
    return res


def _read_ppt_legacy_original(source_path: Path) -> dict[str, Any]:
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if soffice:
        with tempfile.TemporaryDirectory(prefix="doc_rag_lens_ppt_") as tmp:
            tmp_dir = Path(tmp)
            res = subprocess.run(
                [soffice, "--headless", "--convert-to", "pptx", "--outdir", str(tmp_dir), str(source_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            converted = tmp_dir / f"{source_path.stem}.pptx"
            if res.returncode == 0 and converted.is_file():
                return _read_pptx_original(converted, converted_from=".ppt")

    return {
        "viewer_type": "binary",
        "reason": "Legacy .ppt preview requires LibreOffice (`soffice`).",
    }


def read_original_document(source_path: Path, doc_id: int) -> dict[str, Any]:
    """Read original source file directly from disk into a Lens-renderable payload."""
    if not source_path.is_file():
        return {
            "viewer_type": "missing",
            "reason": f"Original source file not found on disk: {source_path}",
        }

    ext = source_path.suffix.lower()
    try:
        if ext == ".pdf":
            return _read_pdf_original(source_path, doc_id)
        if ext in IMAGE_EXTENSIONS:
            return _read_image_original(source_path, doc_id)
        if ext == ".xlsx":
            return _read_xlsx_original(source_path)
        if ext == ".xls":
            return _read_xls_original(source_path)
        if ext == ".docx":
            return _read_docx_original(source_path)
        if ext == ".doc":
            return _read_doc_legacy_original(source_path)
        if ext == ".pptx":
            return _read_pptx_original(source_path)
        if ext == ".ppt":
            return _read_ppt_legacy_original(source_path)
        if ext in TEXT_EXTENSIONS:
            return _read_text_original(source_path)
        return {
            "viewer_type": "binary",
            "reason": f"Inline preview is not supported for '{ext}' files.",
            "raw_url": f"/api/documents/{doc_id}/raw?download=1",
        }
    except Exception as exc:
        logger.warning("Failed reading original document %s: %s", source_path, exc)
        return {
            "viewer_type": "error",
            "reason": f"Could not parse original file ({source_path.name}): {exc}",
            "raw_url": f"/api/documents/{doc_id}/raw?download=1",
        }
