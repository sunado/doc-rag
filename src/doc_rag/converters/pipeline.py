"""Document-to-Markdown support tool pipeline: converts folder files into `.temp/` and resolves images via OCR tool calls."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

from doc_rag.config import AppConfig
from doc_rag.converters.base import (
    ConversionOutput,
    compute_file_hash,
    doc_slug,
    make_location_marker,
)
from doc_rag.converters.docx_converter import convert_doc_legacy, convert_docx
from doc_rag.converters.pdf_converter import convert_pdf
from doc_rag.converters.pptx_converter import convert_ppt_legacy, convert_pptx
from doc_rag.converters.text_converter import convert_text_or_markdown
from doc_rag.converters.xlsx_converter import convert_xls, convert_xlsx
from doc_rag.llm.tools import ImageOCRAgent
from doc_rag.models import ConvertedDocument
from doc_rag.ocr.paddle_ocr import resolve_ocr_workers

logger = logging.getLogger(__name__)


def _convert_with_markitdown(source_path: Path) -> ConversionOutput:
    """Optional MarkItDown converter backend (`pip install markitdown`)."""
    try:
        from markitdown import MarkItDown  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "converter.backend='markitdown' requires `markitdown`. "
            "Install it with `pip install markitdown` or switch converter.backend to 'builtin'."
        ) from exc

    md = MarkItDown()
    result = md.convert(str(source_path))
    text = (getattr(result, "text_content", None) or str(result)).strip()
    wrapped = f"{make_location_marker('Document')}\n# {source_path.name}\n\n{text}\n"
    return ConversionOutput(markdown=wrapped, images=[])


def convert_single_document(
    source_path: Path,
    config: AppConfig,
    root_folder: Path | None = None,
    ocr_agent: ImageOCRAgent | None = None,
    run_ocr: bool = True,
    on_status: Callable[[str], None] | None = None,
) -> ConvertedDocument:
    """Convert one document to `.temp/<slug>.md`, run LLM OCR tool calls on extracted images, and save."""
    resolved = source_path.expanduser().resolve()
    stat = resolved.stat()
    file_hash = compute_file_hash(resolved)

    temp_root = config.paths.temp_dir.resolve()
    md_dir = temp_root / "markdown"
    slug = doc_slug(resolved, root_folder=root_folder)
    assets_dir = temp_root / "assets" / slug
    md_dir.mkdir(parents=True, exist_ok=True)
    temp_md_path = md_dir / f"{slug}.md"

    ext = resolved.suffix.lower()
    if config.converter.backend == "markitdown":
        conv = _convert_with_markitdown(resolved)
    elif ext == ".pdf":
        conv = convert_pdf(
            resolved,
            assets_dir=assets_dir,
            config=config.converter,
            on_status=on_status,
        )
    elif ext == ".docx":
        conv = convert_docx(resolved, assets_dir=assets_dir)
    elif ext == ".doc":
        conv = convert_doc_legacy(resolved, assets_dir=assets_dir)
    elif ext == ".xlsx":
        conv = convert_xlsx(resolved, assets_dir=assets_dir)
    elif ext == ".xls":
        conv = convert_xls(resolved, assets_dir=assets_dir)
    elif ext == ".pptx":
        conv = convert_pptx(resolved, assets_dir=assets_dir)
    elif ext == ".ppt":
        conv = convert_ppt_legacy(resolved, assets_dir=assets_dir)
    elif ext in {".txt", ".md"}:
        conv = convert_text_or_markdown(resolved, assets_dir=assets_dir)
    else:
        raise ValueError(f"Unsupported file extension: {ext}")

    markdown = conv.markdown
    tool_calls_used = 0
    fallback_used = 0

    if run_ocr and config.ocr.enabled and conv.images and ocr_agent is not None:
        # Pre-extract surrounding contexts against the original markdown before parallel OCR
        image_contexts: list[str] = []
        for img in conv.images:
            idx = markdown.find(img.placeholder_token)
            context = ""
            if idx != -1:
                context = markdown[max(0, idx - 300) : min(len(markdown), idx + 300)]
            image_contexts.append(context)

        def _run_one_ocr(item: tuple[int, str]) -> tuple[str, bool, bool]:
            i, ctx = item
            img = conv.images[i]
            if on_status:
                on_status(f"OCR ({img.location_label}): {img.image_path.name}")
            try:
                return ocr_agent.parse_image_via_llm_tool(img, surrounding_context=ctx)
            except Exception as exc:
                logger.warning("OCR skipped for %s: %s", img.image_path.name, exc)
                return ("", False, False)

        workers = resolve_ocr_workers(config.ocr)
        if workers > 1 and len(conv.images) > 1 and not config.ocr.use_llm_tool_calling:
            pool_getter = getattr(ocr_agent.ocr_service, "get_worker_pool", None)
            if callable(pool_getter):
                pool = pool_getter(workers)
                ocr_results = list(pool.map(_run_one_ocr, enumerate(image_contexts)))
            else:
                with ThreadPoolExecutor(max_workers=min(workers, len(conv.images))) as pool:
                    ocr_results = list(pool.map(_run_one_ocr, enumerate(image_contexts)))
        else:
            ocr_results = [_run_one_ocr((i, ctx)) for i, ctx in enumerate(image_contexts)]

        for img, (ocr_md, used_tool, used_fb) in zip(conv.images, ocr_results):
            if used_tool:
                tool_calls_used += 1
            if used_fb:
                fallback_used += 1

            if ocr_md:
                replacement = (
                    f"### OCR Content ({img.location_label} - {img.image_path.name})\n\n"
                    f"{ocr_md}\n"
                )
            else:
                replacement = f"_[Unparsed image: {img.image_path.name} at {img.location_label}]_"

            if img.placeholder_token in markdown:
                markdown = markdown.replace(img.placeholder_token, replacement, 1)
            else:
                markdown = f"{markdown}\n\n{replacement}\n"

    temp_md_path.write_text(markdown, encoding="utf-8")

    return ConvertedDocument(
        source_path=resolved,
        file_hash=file_hash,
        file_size=stat.st_size,
        mtime=stat.st_mtime,
        temp_md_path=temp_md_path,
        markdown=markdown,
        images=conv.images,
        ocr_tool_calls_used=tool_calls_used,
        ocr_fallback_used=fallback_used,
    )
