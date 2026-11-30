"""PowerPoint (.pptx and legacy .ppt) converter preserving slides, tables, charts, speaker notes, and images."""

from __future__ import annotations

import hashlib
import logging
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Iterator

from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE

from doc_rag.converters.base import (
    ConversionOutput,
    make_image_placeholder,
    make_location_marker,
    rows_to_markdown_table,
)
from doc_rag.models import ExtractedImage

logger = logging.getLogger(__name__)

_MIN_IMAGE_DIM = 32
_RASTER_IMAGE_EXTS = {"png", "jpg", "jpeg", "webp", "bmp", "gif", "tiff", "tif"}


def _iter_shapes(shapes: Any) -> Iterator[Any]:
    """Yield shapes in visual order, recursively traversing grouped shapes."""
    for shape in shapes:
        if getattr(shape, "shape_type", None) == MSO_SHAPE_TYPE.GROUP:
            yield from _iter_shapes(shape.shapes)
        else:
            yield shape


def _extract_text_frame(text_frame: Any) -> str:
    """Extract clean Markdown text/bullets from a PowerPoint text frame."""
    lines: list[str] = []
    for para in text_frame.paragraphs:
        text = " ".join(para.text.split())
        if not text:
            continue
        level = getattr(para, "level", 0) or 0
        if level > 0:
            indent = "  " * (level - 1)
            lines.append(f"{indent}- {text}")
        else:
            lines.append(text)
    return "\n".join(lines).strip()


def _extract_table_markdown(table: Any) -> str:
    """Convert a PowerPoint table shape into a GitHub-Flavored Markdown table."""
    rows: list[list[str]] = []
    for row in table.rows:
        rows.append([cell.text.strip() for cell in row.cells])
    return rows_to_markdown_table(rows)


def _extract_chart_markdown(chart: Any) -> str:
    """Best-effort extraction of chart title and data series into Markdown."""
    blocks: list[str] = []
    try:
        if getattr(chart, "has_title", False) and chart.chart_title.has_text_frame:
            title = " ".join(chart.chart_title.text_frame.text.split())
            if title:
                blocks.append(f"### Chart: {title}")
    except Exception:
        pass

    try:
        plots = list(getattr(chart, "plots", []) or [])
        if plots:
            plot = plots[0]
            categories = [str(c) for c in (getattr(plot, "categories", []) or [])]
            series_list = list(getattr(plot, "series", []) or [])
            if series_list:
                headers = ["Category"] + [str(getattr(s, "name", "") or f"Series {i}") for i, s in enumerate(series_list, 1)]
                max_len = max(
                    len(categories),
                    max((len(getattr(s, "values", []) or []) for s in series_list), default=0),
                )
                rows: list[list[str]] = [headers]
                for idx in range(max_len):
                    cat = categories[idx] if idx < len(categories) else str(idx + 1)
                    vals: list[str] = [cat]
                    for s in series_list:
                        s_vals = list(getattr(s, "values", []) or [])
                        v = s_vals[idx] if idx < len(s_vals) else ""
                        vals.append("" if v is None else str(v))
                    rows.append(vals)
                md_table = rows_to_markdown_table(rows)
                if md_table:
                    blocks.append(md_table)
    except Exception as exc:
        logger.debug("Chart data extraction skipped: %s", exc)

    return "\n\n".join(blocks).strip()


def _convert_legacy_ppt_to_pptx(source_path: Path, work_dir: Path) -> Path | None:
    """Convert legacy binary `.ppt` to `.pptx` using LibreOffice (Linux/Windows) or PowerPoint COM (Windows)."""
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if soffice:
        cmd = [
            soffice,
            "--headless",
            "--convert-to",
            "pptx",
            "--outdir",
            str(work_dir),
            str(source_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        converted = work_dir / f"{source_path.stem}.pptx"
        if res.returncode == 0 and converted.exists():
            return converted
        logger.warning("LibreOffice .ppt conversion failed: %s", res.stderr.strip())

    if platform.system() == "Windows":  # pragma: no cover - Windows only
        try:
            import win32com.client  # type: ignore[import-not-found]

            powerpoint = win32com.client.Dispatch("PowerPoint.Application")
            out_path = work_dir / f"{source_path.stem}.pptx"
            pres = powerpoint.Presentations.Open(str(source_path.resolve()), WithWindow=False)
            try:
                pres.SaveAs(str(out_path.resolve()), 24)  # ppSaveAsOpenXMLPresentation
            finally:
                pres.Close()
                powerpoint.Quit()
            if out_path.exists():
                return out_path
        except Exception as exc:
            logger.warning("PowerPoint COM .ppt conversion failed: %s", exc)

    return None


def convert_ppt_legacy(source_path: Path, assets_dir: Path) -> ConversionOutput:
    """Convert legacy binary `.ppt` presentations cross-platform."""
    with tempfile.TemporaryDirectory(prefix="doc_rag_ppt_") as tmp:
        tmp_dir = Path(tmp)
        pptx_path = _convert_legacy_ppt_to_pptx(source_path, tmp_dir)
        if pptx_path is not None:
            return convert_pptx(
                pptx_path,
                assets_dir=assets_dir,
                display_name=source_path.name,
                source_override=source_path,
            )

    raise RuntimeError(
        f"Cannot convert legacy .ppt file '{source_path.name}'. "
        "Install LibreOffice (`soffice` on PATH — works on Windows & Linux) "
        "or Microsoft PowerPoint + `pywin32` (Windows)."
    )


def convert_pptx(
    source_path: Path,
    assets_dir: Path,
    display_name: str | None = None,
    source_override: Path | None = None,
) -> ConversionOutput:
    """Convert `.pptx` presentation into per-slide Markdown with tables, charts, speaker notes, and images."""
    prs = Presentation(str(source_path))
    actual_source = source_override or source_path
    title = display_name or source_path.name

    sections: list[str] = [f"# {title}"]
    images: list[ExtractedImage] = []
    assets_created = False
    img_counter = 0

    def _ensure_assets_dir() -> None:
        nonlocal assets_created
        if not assets_created:
            assets_dir.mkdir(parents=True, exist_ok=True)
            assets_created = True

    for slide_num, slide in enumerate(prs.slides, start=1):
        loc_label = f"Slide {slide_num}"
        title_shape = slide.shapes.title
        slide_title = ""
        if title_shape is not None and getattr(title_shape, "has_text_frame", False):
            slide_title = " ".join(title_shape.text_frame.text.split())

        heading = f"## {loc_label}: {slide_title}" if slide_title else f"## {loc_label}"
        slide_parts: list[str] = [
            make_location_marker(loc_label),
            heading,
        ]

        seen_slide_image_hashes: set[str] = set()

        for shape in _iter_shapes(slide.shapes):
            if title_shape is not None and shape == title_shape:
                continue

            if getattr(shape, "has_table", False):
                md_table = _extract_table_markdown(shape.table)
                if md_table:
                    slide_parts.append(md_table)
                continue

            if getattr(shape, "has_chart", False):
                chart_md = _extract_chart_markdown(shape.chart)
                if chart_md:
                    slide_parts.append(chart_md)
                continue

            if getattr(shape, "shape_type", None) == MSO_SHAPE_TYPE.PICTURE:
                try:
                    img = shape.image
                    blob = img.blob
                    ext = (img.ext or "png").lower().replace("jpeg", "jpg")
                    if ext not in _RASTER_IMAGE_EXTS:
                        continue
                    try:
                        w, h = img.size
                        if w < _MIN_IMAGE_DIM or h < _MIN_IMAGE_DIM:
                            continue
                    except Exception:
                        pass
                    digest = hashlib.sha1(blob).hexdigest()
                    if digest in seen_slide_image_hashes:
                        continue
                    seen_slide_image_hashes.add(digest)

                    _ensure_assets_dir()
                    img_counter += 1
                    img_id = f"pptx_s{slide_num}_img{img_counter:03d}"
                    img_file = assets_dir / f"{img_id}.{ext}"
                    img_file.write_bytes(blob)
                    placeholder = make_image_placeholder(img_id, img_file, loc_label)
                    images.append(
                        ExtractedImage(
                            image_id=img_id,
                            image_path=img_file,
                            source_file=actual_source,
                            location_label=loc_label,
                            caption=f"Embedded image on {loc_label}",
                            placeholder_token=placeholder,
                        )
                    )
                    slide_parts.append(placeholder)
                except Exception as exc:
                    logger.warning("Failed extracting image from %s (%s): %s", title, loc_label, exc)
                continue

            if getattr(shape, "has_text_frame", False):
                text = _extract_text_frame(shape.text_frame)
                if text:
                    slide_parts.append(text)

        # Include speaker notes when present
        try:
            if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None:
                notes_text = _extract_text_frame(slide.notes_slide.notes_text_frame)
                if notes_text:
                    slide_parts.append(f"### Speaker Notes ({loc_label})\n\n{notes_text}")
        except Exception as exc:
            logger.debug("Speaker notes skipped on %s (%s): %s", title, loc_label, exc)

        sections.append("\n\n".join(slide_parts))

    return ConversionOutput(
        markdown="\n\n".join(sections).strip() + "\n",
        images=images,
        metadata={"total_slides": len(prs.slides)},
    )
