"""DOCX and legacy DOC converter preserving headings, tables, and embedded images."""

from __future__ import annotations

import logging
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Iterator

from docx import Document
from docx.document import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

from doc_rag.converters.base import (
    ConversionOutput,
    make_image_placeholder,
    make_location_marker,
    rows_to_markdown_table,
)
from doc_rag.models import ExtractedImage

logger = logging.getLogger(__name__)


def _iter_block_items(doc: DocxDocument) -> Iterator[Paragraph | Table]:
    """Yield paragraphs and tables in exact visual document order."""
    body = doc.element.body
    for child in body.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, doc)
        elif isinstance(child, CT_Tbl):
            yield Table(child, doc)


def _heading_level(style_name: str | None) -> int | None:
    if not style_name:
        return None
    lower = style_name.lower()
    if lower.startswith("heading"):
        parts = lower.split()
        for part in parts[1:]:
            if part.isdigit():
                return max(1, min(6, int(part)))
        return 1
    if lower == "title":
        return 1
    return None


def _extract_paragraph_rids(paragraph: Paragraph) -> list[str]:
    """Find embedded image relationship IDs (a:blip r:embed) inside a paragraph."""
    rids: list[str] = []
    for blip in paragraph._p.xpath(".//*[local-name()='blip']"):
        for attr_name, attr_val in blip.attrib.items():
            if attr_name.endswith("embed") and attr_val:
                rids.append(attr_val)
    return rids


def _convert_legacy_doc_to_docx(source_path: Path, work_dir: Path) -> Path | None:
    """Convert legacy `.doc` to `.docx` using LibreOffice (Linux/Windows) or Word COM (Windows)."""
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if soffice:
        cmd = [
            soffice,
            "--headless",
            "--convert-to",
            "docx",
            "--outdir",
            str(work_dir),
            str(source_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        converted = work_dir / f"{source_path.stem}.docx"
        if res.returncode == 0 and converted.exists():
            return converted
        logger.warning("LibreOffice .doc conversion failed: %s", res.stderr.strip())

    if platform.system() == "Windows":  # pragma: no cover - Windows only
        try:
            import win32com.client  # type: ignore[import-not-found]

            word = win32com.client.Dispatch("Word.Application")
            word.Visible = False
            out_path = work_dir / f"{source_path.stem}.docx"
            doc = word.Documents.Open(str(source_path.resolve()))
            try:
                doc.SaveAs(str(out_path.resolve()), FileFormat=16)  # wdFormatXMLDocument
            finally:
                doc.Close()
                word.Quit()
            if out_path.exists():
                return out_path
        except Exception as exc:
            logger.warning("Word COM .doc conversion failed: %s", exc)

    return None


def convert_doc_legacy(source_path: Path, assets_dir: Path) -> ConversionOutput:
    """Convert legacy binary `.doc` files cross-platform."""
    with tempfile.TemporaryDirectory(prefix="doc_rag_doc_") as tmp:
        tmp_dir = Path(tmp)
        docx_path = _convert_legacy_doc_to_docx(source_path, tmp_dir)
        if docx_path is not None:
            out = convert_docx(docx_path, assets_dir, display_name=source_path.name, source_override=source_path)
            return out

    # Fallback: antiword (commonly available on Linux)
    antiword = shutil.which("antiword")
    if antiword:
        res = subprocess.run([antiword, str(source_path)], capture_output=True, text=True, check=False)
        if res.returncode == 0 and res.stdout.strip():
            md = "\n\n".join(
                [
                    make_location_marker("Document"),
                    f"# {source_path.name}",
                    res.stdout.strip(),
                ]
            )
            return ConversionOutput(markdown=md + "\n", images=[])

    raise RuntimeError(
        f"Cannot convert legacy .doc file '{source_path.name}'. "
        "Install LibreOffice (`soffice` on PATH — works on Windows & Linux), "
        "`antiword` (Linux), or Microsoft Word + `pywin32` (Windows)."
    )


def convert_docx(
    source_path: Path,
    assets_dir: Path,
    display_name: str | None = None,
    source_override: Path | None = None,
) -> ConversionOutput:
    """Convert `.docx` into Markdown with heading sections, GFM tables, and extracted images."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    doc = Document(str(source_path))
    actual_source = source_override or source_path
    title = display_name or source_path.name

    parts: list[str] = [
        make_location_marker("Document"),
        f"# {title}",
    ]
    images: list[ExtractedImage] = []
    saved_rids: dict[str, ExtractedImage] = {}
    img_counter = 0
    block_idx = 0

    for block in _iter_block_items(doc):
        block_idx += 1
        if isinstance(block, Paragraph):
            text = block.text.strip()
            if text:
                level = _heading_level(block.style.name if block.style else None)
                if level is not None:
                    # Shift heading under document H1 cleanly
                    hashes = "#" * min(6, level + 1)
                    parts.append(f"{hashes} {text}")
                else:
                    parts.append(text)

            for rid in _extract_paragraph_rids(block):
                if rid in saved_rids:
                    parts.append(saved_rids[rid].placeholder_token)
                    continue
                rel = doc.part.rels.get(rid)
                if rel is None or not hasattr(rel, "target_part"):
                    continue
                target_part = rel.target_part
                blob = target_part.blob
                content_type = getattr(target_part, "content_type", "image/png")
                ext = content_type.split("/")[-1].replace("jpeg", "jpg").split("+")[0]
                if ext not in {"png", "jpg", "webp", "bmp", "gif", "tiff"}:
                    ext = "png"
                img_counter += 1
                img_id = f"docx_img{img_counter:03d}"
                img_file = assets_dir / f"{img_id}.{ext}"
                img_file.write_bytes(blob)
                loc_label = f"Paragraph {block_idx}"
                placeholder = make_image_placeholder(img_id, img_file, loc_label)
                extracted = ExtractedImage(
                    image_id=img_id,
                    image_path=img_file,
                    source_file=actual_source,
                    location_label=loc_label,
                    caption=f"Embedded image at {loc_label}",
                    placeholder_token=placeholder,
                )
                saved_rids[rid] = extracted
                images.append(extracted)
                parts.append(placeholder)

        elif isinstance(block, Table):
            rows: list[list[str]] = []
            for row in block.rows:
                rows.append([cell.text.strip() for cell in row.cells])
            md_table = rows_to_markdown_table(rows)
            if md_table:
                parts.append(md_table)

    return ConversionOutput(markdown="\n\n".join(parts).strip() + "\n", images=images)
