"""PDF converter using PyMuPDF (fitz): detects text vs image-only pages before rendering images for OCR."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal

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

PDFPageType = Literal["text", "image_only", "empty"]
PDFDocumentType = Literal["text", "image_only", "mixed", "empty"]

_MIN_IMAGE_DIM = 32


@dataclass(slots=True)
class PDFPageInspection:
    """Classification details for a single PDF page."""

    page_num: int
    page_type: PDFPageType
    text: str
    meaningful_chars: int
    has_images: bool
    has_drawings: bool = False


@dataclass(slots=True)
class PDFInspectionResult:
    """Document-level and per-page PDF type detection summary."""

    pdf_type: PDFDocumentType
    total_pages: int
    text_pages: int
    image_only_pages: int
    empty_pages: int
    pages: list[PDFPageInspection] = field(default_factory=list)


def _page_has_non_tiny_images(page: pymupdf.Page, min_dim: int = _MIN_IMAGE_DIM) -> bool:
    """Check quickly whether a PDF page contains at least one non-trivial raster image."""
    try:
        infos = page.get_image_info(xrefs=False)
        for info in infos:
            if info.get("width", 0) >= min_dim and info.get("height", 0) >= min_dim:
                return True
        if infos:
            return False
    except Exception:
        pass

    # Fallback if get_image_info() was unavailable or returned nothing for an unusual XObject
    return bool(page.get_images(full=True))


def classify_pdf_page(
    page: pymupdf.Page,
    page_num: int,
    min_chars: int = 40,
) -> PDFPageInspection:
    """Classify one PDF page as copyable `text`, `image_only`, or `empty`."""
    text = (page.get_text("text") or "").strip()
    meaningful_chars = len("".join(text.split()))
    has_images = False
    has_drawings = False

    if meaningful_chars >= min_chars:
        page_type: PDFPageType = "text"
    else:
        has_images = _page_has_non_tiny_images(page)
        if has_images:
            page_type = "image_only"
        elif meaningful_chars == 0:
            has_drawings = bool(page.get_drawings())
            page_type = "image_only" if has_drawings else "empty"
        else:
            # Short text-only page (e.g. a section title page) with no raster images
            page_type = "text"

    return PDFPageInspection(
        page_num=page_num,
        page_type=page_type,
        text=text,
        meaningful_chars=meaningful_chars,
        has_images=has_images,
        has_drawings=has_drawings,
    )


def _inspect_open_pdf(doc: pymupdf.Document, min_chars: int = 40) -> PDFInspectionResult:
    pages: list[PDFPageInspection] = []
    text_pages = 0
    image_only_pages = 0
    empty_pages = 0

    for page_index in range(len(doc)):
        info = classify_pdf_page(doc[page_index], page_num=page_index + 1, min_chars=min_chars)
        pages.append(info)
        if info.page_type == "text":
            text_pages += 1
        elif info.page_type == "image_only":
            image_only_pages += 1
        else:
            empty_pages += 1

    if text_pages > 0 and image_only_pages == 0:
        pdf_type: PDFDocumentType = "text"
    elif image_only_pages > 0 and text_pages == 0:
        pdf_type = "image_only"
    elif text_pages > 0 and image_only_pages > 0:
        pdf_type = "mixed"
    else:
        pdf_type = "empty"

    return PDFInspectionResult(
        pdf_type=pdf_type,
        total_pages=len(doc),
        text_pages=text_pages,
        image_only_pages=image_only_pages,
        empty_pages=empty_pages,
        pages=pages,
    )


def inspect_pdf(source_path: Path, min_chars: int = 40) -> PDFInspectionResult:
    """Inspect a PDF file and classify whether it is copyable `text`, `image_only`, `mixed`, or `empty`."""
    doc = pymupdf.open(str(source_path))
    try:
        return _inspect_open_pdf(doc, min_chars=min_chars)
    finally:
        doc.close()


def convert_pdf(
    source_path: Path,
    assets_dir: Path,
    config: ConverterConfig,
    on_status: Callable[[str], None] | None = None,
) -> ConversionOutput:
    """Convert a PDF file to Markdown, checking each page's type before rendering images for OCR.

    - Copyable-text pages (`text`): extract text and native tables directly; skip image conversion
      unless `config.extract_pdf_embedded_images` is explicitly enabled.
    - Image-only/scanned pages (`image_only`): render the page to PNG at `config.pdf_render_dpi`
      for OCR when `config.render_scanned_pdf_pages` is enabled.
    - Blank pages (`empty`): skip image rendering.
    """
    images: list[ExtractedImage] = []
    sections: list[str] = [f"# {source_path.name}"]
    assets_created = False

    def _ensure_assets_dir() -> None:
        nonlocal assets_created
        if not assets_created:
            assets_dir.mkdir(parents=True, exist_ok=True)
            assets_created = True

    doc = pymupdf.open(str(source_path))
    try:
        inspection = _inspect_open_pdf(doc, min_chars=config.scanned_page_min_chars)
        status_msg = (
            f"PDF type: {inspection.pdf_type} "
            f"({inspection.text_pages} text, {inspection.image_only_pages} image-only"
            + (f", {inspection.empty_pages} empty" if inspection.empty_pages else "")
            + f" pages): {source_path.name}"
        )
        logger.info(status_msg)
        if on_status:
            on_status(status_msg)

        img_counter = 0
        for page_index, page_info in enumerate(inspection.pages):
            page = doc[page_index]
            page_num = page_info.page_num
            loc_label = f"Page {page_num}"
            page_parts: list[str] = [
                make_location_marker(loc_label),
                f"## {loc_label}",
            ]

            if page_info.page_type == "text":
                if page_info.text:
                    page_parts.append(page_info.text)

                # Extract structured native tables on copyable-text pages if PyMuPDF detects them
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
                    logger.debug(
                        "PDF native table extraction skipped on %s p.%d: %s",
                        source_path.name,
                        page_num,
                        exc,
                    )

                if table_blocks:
                    page_parts.extend(table_blocks)

                # Opt-in only: extract embedded raster images from copyable-text pages
                if config.extract_pdf_embedded_images:
                    seen_xrefs: set[int] = set()
                    for img_info in page.get_images(full=True):
                        xref = img_info[0]
                        if xref in seen_xrefs:
                            continue
                        seen_xrefs.add(xref)
                        try:
                            base_img = doc.extract_image(xref)
                            if (
                                base_img.get("width", 0) < _MIN_IMAGE_DIM
                                or base_img.get("height", 0) < _MIN_IMAGE_DIM
                            ):
                                continue
                            _ensure_assets_dir()
                            img_counter += 1
                            img_ext = base_img.get("ext", "png")
                            img_id = f"pdf_p{page_num}_img{img_counter:03d}"
                            img_file = assets_dir / f"{img_id}.{img_ext}"
                            img_file.write_bytes(base_img["image"])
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
                            logger.warning(
                                "Failed extracting image xref=%s from %s: %s",
                                xref,
                                source_path.name,
                                exc,
                            )

            elif page_info.page_type == "image_only":
                if page_info.text:
                    page_parts.append(page_info.text)

                if config.render_scanned_pdf_pages:
                    _ensure_assets_dir()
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

    return ConversionOutput(
        markdown="\n\n".join(sections).strip() + "\n",
        images=images,
        metadata={
            "pdf_type": inspection.pdf_type,
            "total_pages": inspection.total_pages,
            "text_pages": inspection.text_pages,
            "image_only_pages": inspection.image_only_pages,
            "empty_pages": inspection.empty_pages,
        },
    )
