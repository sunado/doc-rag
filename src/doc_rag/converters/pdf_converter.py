"""PDF converter using PyMuPDF (fitz): preserves page markers, extracts embedded images & scanned pages."""

from __future__ import annotations

import logging
from pathlib import Path

import pymupdf

from doc_rag.config import ConverterConfig
from doc_rag.converters.base import (
    ConversionOutput,
    make_image_placeholder,
    make_location_marker,
    rows_to_markdown_table,
)
from doc_rag.models import ExtractedImage

logger = logging.getLogger(__name__)


def convert_pdf(
    source_path: Path,
    assets_dir: Path,
    config: ConverterConfig,
) -> ConversionOutput:
    """Convert a PDF file to Markdown with page location markers and extracted image assets."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    images: list[ExtractedImage] = []
    sections: list[str] = [f"# {source_path.name}"]

    doc = pymupdf.open(str(source_path))
    try:
        img_counter = 0
        for page_index in range(len(doc)):
            page = doc[page_index]
            page_num = page_index + 1
            loc_label = f"Page {page_num}"
            page_parts: list[str] = [
                make_location_marker(loc_label),
                f"## {loc_label}",
            ]

            text = (page.get_text("text") or "").strip()

            # Also extract structured native tables if PyMuPDF detects them
            table_blocks: list[str] = []
            try:
                tables = page.find_tables()
                if tables and getattr(tables, "tables", None):
                    for t_idx, tbl in enumerate(tables.tables, start=1):
                        extracted = tbl.extract()
                        if extracted:
                            md_table = rows_to_markdown_table(
                                [[str(cell or "") for cell in row] for row in extracted]
                            )
                            if md_table:
                                table_blocks.append(f"### Table {t_idx} ({loc_label})\n\n{md_table}")
            except Exception as exc:  # pragma: no cover - optional PyMuPDF table detection
                logger.debug("PDF native table extraction skipped on %s p.%d: %s", source_path.name, page_num, exc)

            if text:
                page_parts.append(text)
            if table_blocks:
                page_parts.extend(table_blocks)

            # Extract embedded raster images
            page_images = page.get_images(full=True)
            seen_xrefs: set[int] = set()
            for img_info in page_images:
                xref = img_info[0]
                if xref in seen_xrefs:
                    continue
                seen_xrefs.add(xref)
                try:
                    base_img = doc.extract_image(xref)
                    img_bytes = base_img["image"]
                    img_ext = base_img.get("ext", "png")
                    # Skip tiny icons / 1px spacers
                    if base_img.get("width", 0) < 32 or base_img.get("height", 0) < 32:
                        continue
                    img_counter += 1
                    img_id = f"pdf_p{page_num}_img{img_counter:03d}"
                    img_file = assets_dir / f"{img_id}.{img_ext}"
                    img_file.write_bytes(img_bytes)
                    placeholder = make_image_placeholder(img_id, img_file, loc_label)
                    images.append(
                        ExtractedImage(
                            image_id=img_id,
                            image_path=img_file,
                            source_file=source_path,
                            location_label=loc_label,
                            caption=f"Embedded image on {loc_label}",
                            placeholder_token=placeholder,
                        )
                    )
                    page_parts.append(placeholder)
                except Exception as exc:
                    logger.warning("Failed extracting image xref=%s from %s: %s", xref, source_path.name, exc)

            # Detect scanned PDF page (almost no selectable text) -> render full page for OCR tool
            if (
                config.render_scanned_pdf_pages
                and len(text) < config.scanned_page_min_chars
                and not page_images
            ):
                img_counter += 1
                img_id = f"pdf_p{page_num}_scan{img_counter:03d}"
                img_file = assets_dir / f"{img_id}.png"
                pix = page.get_pixmap(dpi=config.pdf_render_dpi)
                pix.save(str(img_file))
                placeholder = make_image_placeholder(img_id, img_file, loc_label)
                images.append(
                    ExtractedImage(
                        image_id=img_id,
                        image_path=img_file,
                        source_file=source_path,
                        location_label=loc_label,
                        caption=f"Scanned {loc_label}",
                        placeholder_token=placeholder,
                    )
                )
                page_parts.append(placeholder)

            sections.append("\n\n".join(page_parts))
    finally:
        doc.close()

    return ConversionOutput(markdown="\n\n".join(sections).strip() + "\n", images=images)
