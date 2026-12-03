"""Read-only workload inspector and indexing time estimator for `doc_rag check`."""

from __future__ import annotations

import hashlib
import logging
import math
import os
import shutil
import sqlite3
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

import pymupdf
from docx import Document as DocxDocument
from openpyxl import load_workbook
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE

from doc_rag.config import AppConfig
from doc_rag.converters.base import compute_file_hash, discover_documents, normalize_file_path
from doc_rag.converters.pdf_converter import _MIN_IMAGE_DIM, _inspect_open_pdf
from doc_rag.converters.pptx_converter import _RASTER_IMAGE_EXTS, _iter_shapes
from doc_rag.llm.client import EmbeddingClient, LLMClient

logger = logging.getLogger(__name__)

FileCheckStatus = Literal["new", "modified", "unchanged", "force_reindex", "error"]

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"}

# Average token budgets per LLM operation based on Doc-RAG's actual prompts in extractor.py & tools.py
_KG_PROMPT_TOKENS_BASE = 110.0
_KG_PROMPT_TOKENS_BASE_COMPACT = 85.0
_KG_COMPLETION_TOKENS_AVG = 220.0
_KG_COMPLETION_TOKENS_COMPACT = 115.0
_OCR_TOOL_PROMPT_TOKENS = 900.0  # Round 1 (~250) + Round 2 (~650)
_OCR_TOOL_COMPLETION_TOKENS = 260.0  # Tool JSON (~40) + cleaned Markdown (~220)
_CHARS_PER_TOKEN = 4.0


@dataclass(slots=True)
class RuntimeProfile:
    """Measured or baseline throughput profile for the current hardware and backend."""

    llm_device: str
    ocr_device: str
    ocr_engine: str
    cpu_count: int
    cuda_detected: bool
    probe_attempted: bool = False
    llm_online: bool = False
    llm_status_message: str = ""
    probed_llm: bool = False
    prompt_tokens_per_sec: float = 150.0
    gen_tokens_per_sec: float = 32.0
    embedding_provider_effective: str = "llama-server"
    probed_embedding: bool = False
    embedding_sec_per_text: float = 0.12
    ocr_init_seconds: float = 8.0
    ocr_sec_per_image: float = 7.5
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "llm_device": self.llm_device,
            "ocr_device": self.ocr_device,
            "ocr_engine": self.ocr_engine,
            "cpu_count": self.cpu_count,
            "cuda_detected": self.cuda_detected,
            "probe_attempted": self.probe_attempted,
            "llm_online": self.llm_online,
            "llm_status_message": self.llm_status_message,
            "probed_llm": self.probed_llm,
            "prompt_tokens_per_sec": round(self.prompt_tokens_per_sec, 1),
            "gen_tokens_per_sec": round(self.gen_tokens_per_sec, 1),
            "embedding_provider_effective": self.embedding_provider_effective,
            "probed_embedding": self.probed_embedding,
            "embedding_sec_per_text": round(self.embedding_sec_per_text, 4),
            "ocr_init_seconds": round(self.ocr_init_seconds, 2),
            "ocr_sec_per_image": round(self.ocr_sec_per_image, 2),
            "notes": list(self.notes),
        }


@dataclass(slots=True)
class FileCheckEstimate:
    """Per-file workload metrics and estimated processing time."""

    file_path: str
    file_name: str
    file_ext: str
    file_size: int
    status: FileCheckStatus
    detail: str = ""
    pages_or_sheets: int = 0
    text_pages: int = 0
    image_only_pages: int = 0
    text_chars: int = 0
    estimated_chunks: int = 0
    ocr_images: int = 0
    conversion_seconds: float = 0.0
    ocr_seconds: float = 0.0
    kg_seconds: float = 0.0
    embedding_seconds: float = 0.0
    db_seconds: float = 0.0
    total_seconds: float = 0.0
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "file_path": self.file_path,
            "file_name": self.file_name,
            "file_ext": self.file_ext,
            "file_size": self.file_size,
            "status": self.status,
            "detail": self.detail,
            "pages_or_sheets": self.pages_or_sheets,
            "text_pages": self.text_pages,
            "image_only_pages": self.image_only_pages,
            "text_chars": self.text_chars,
            "estimated_chunks": self.estimated_chunks,
            "ocr_images": self.ocr_images,
            "breakdown_seconds": {
                "conversion": round(self.conversion_seconds, 2),
                "ocr": round(self.ocr_seconds, 2),
                "kg_extraction": round(self.kg_seconds, 2),
                "embedding": round(self.embedding_seconds, 2),
                "db_write": round(self.db_seconds, 2),
                "total": round(self.total_seconds, 2),
            },
            "error": self.error,
        }


@dataclass(slots=True)
class IndexCheckEstimate:
    """Full folder check & indexing time estimation report."""

    folder: str
    db_path: str
    db_exists: bool
    force: bool
    ocr_enabled: bool
    ocr_llm_tool_calling: bool
    llm_kg_enabled: bool
    embedding_provider: str
    runtime: RuntimeProfile
    files: list[FileCheckEstimate] = field(default_factory=list)
    total_discovered: int = 0
    new_files: int = 0
    modified_files: int = 0
    force_reindex_files: int = 0
    unchanged_files: int = 0
    error_files: int = 0
    total_size_bytes: int = 0
    process_size_bytes: int = 0
    total_pages_or_sheets: int = 0
    total_text_chars: int = 0
    total_estimated_chunks: int = 0
    total_ocr_images: int = 0
    conversion_seconds: float = 0.0
    ocr_init_seconds: float = 0.0
    ocr_seconds: float = 0.0
    kg_seconds: float = 0.0
    embedding_init_seconds: float = 0.0
    embedding_seconds: float = 0.0
    db_seconds: float = 0.0
    estimated_seconds: float = 0.0
    estimated_low_seconds: float = 0.0
    estimated_high_seconds: float = 0.0
    estimate_without_llm_kg_seconds: float = 0.0
    estimate_without_ocr_seconds: float = 0.0
    inspection_elapsed_seconds: float = 0.0

    @property
    def files_to_process(self) -> int:
        return self.new_files + self.modified_files + self.force_reindex_files

    def to_dict(self) -> dict[str, Any]:
        return {
            "folder": self.folder,
            "db_path": self.db_path,
            "db_exists": self.db_exists,
            "options": {
                "force": self.force,
                "ocr_enabled": self.ocr_enabled,
                "ocr_llm_tool_calling": self.ocr_llm_tool_calling,
                "llm_kg_enabled": self.llm_kg_enabled,
                "embedding_provider": self.embedding_provider,
            },
            "runtime": self.runtime.to_dict(),
            "counts": {
                "total_discovered": self.total_discovered,
                "files_to_process": self.files_to_process,
                "new_files": self.new_files,
                "modified_files": self.modified_files,
                "force_reindex_files": self.force_reindex_files,
                "unchanged_files": self.unchanged_files,
                "error_files": self.error_files,
                "total_size_bytes": self.total_size_bytes,
                "process_size_bytes": self.process_size_bytes,
                "total_pages_or_sheets": self.total_pages_or_sheets,
                "total_text_chars": self.total_text_chars,
                "total_estimated_chunks": self.total_estimated_chunks,
                "total_ocr_images": self.total_ocr_images,
            },
            "estimated_seconds": {
                "expected": round(self.estimated_seconds, 2),
                "low": round(self.estimated_low_seconds, 2),
                "high": round(self.estimated_high_seconds, 2),
                "formatted": format_duration(self.estimated_seconds),
                "formatted_range": (
                    f"{format_duration(self.estimated_low_seconds)} - "
                    f"{format_duration(self.estimated_high_seconds)}"
                ),
                "without_llm_kg": round(self.estimate_without_llm_kg_seconds, 2),
                "without_ocr": round(self.estimate_without_ocr_seconds, 2),
            },
            "stage_breakdown_seconds": {
                "conversion": round(self.conversion_seconds, 2),
                "ocr_init": round(self.ocr_init_seconds, 2),
                "ocr": round(self.ocr_seconds, 2),
                "kg_extraction": round(self.kg_seconds, 2),
                "embedding_init": round(self.embedding_init_seconds, 2),
                "embedding": round(self.embedding_seconds, 2),
                "db_write": round(self.db_seconds, 2),
            },
            "inspection_elapsed_seconds": round(self.inspection_elapsed_seconds, 3),
            "files": [f.to_dict() for f in self.files],
        }


def format_duration(seconds: float) -> str:
    """Format seconds into a concise human-readable duration string."""
    if seconds <= 0.0:
        return "0s"
    if seconds < 1.0:
        return "< 1s"
    if seconds < 10.0:
        return f"{seconds:.1f}s"

    total = int(round(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h {minutes}m {secs}s" if secs else f"{hours}h {minutes}m"
    if minutes > 0:
        return f"{minutes}m {secs}s" if secs else f"{minutes}m"
    return f"{secs}s"


def format_bytes(size_bytes: int) -> str:
    """Format a byte count into a human-readable string (B, KB, MB, GB)."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    value = float(size_bytes)
    for unit in ("KB", "MB", "GB", "TB"):
        value /= 1024.0
        if value < 1024.0 or unit == "TB":
            return f"{value:.1f} {unit}"
    return f"{size_bytes} B"


def load_existing_hashes_readonly(db_path: Path) -> tuple[bool, dict[str, str]]:
    """Read `{file_path: sha256}` from an existing SQLite DB without creating or modifying files."""
    resolved = db_path.expanduser().resolve()
    if not resolved.is_file():
        return (False, {})

    for suffix in ("?mode=ro", "?mode=ro&immutable=1"):
        try:
            conn = sqlite3.connect(f"{resolved.as_uri()}{suffix}", uri=True)
            try:
                rows = conn.execute("SELECT file_path, file_hash FROM documents").fetchall()
                return (True, {str(r[0]): str(r[1]) for r in rows})
            finally:
                conn.close()
        except sqlite3.Error:
            continue
    return (True, {})


def _estimate_chunks_for_text_len(text_len: int, chunk_size: int, chunk_overlap: int) -> int:
    """Estimate number of chunks produced by `chunk_markdown_document` for a contiguous section."""
    if text_len <= 0:
        return 0
    if text_len <= chunk_size:
        return 1
    # Line-boundary flushing makes actual average chunk fill ~90% of chunk_size
    effective_fill = max(1, int(chunk_size * 0.90))
    stride = max(1, effective_fill - max(0, min(chunk_overlap, effective_fill - 1)))
    return 1 + math.ceil(max(0, text_len - effective_fill) / stride)


def _count_xlsx_embedded_images(source_path: Path) -> int:
    """Quickly count embedded image files in an `.xlsx` archive without full drawing parsing."""
    try:
        with zipfile.ZipFile(source_path, "r") as zf:
            media_imgs = [
                n
                for n in zf.namelist()
                if n.startswith("xl/media/") and Path(n).suffix.lower() in _IMAGE_EXTS
            ]
            return len(media_imgs)
    except Exception:
        return 0


def _inspect_file_workload(
    file_path: Path,
    config: AppConfig,
) -> tuple[str, int, int, int, int, int, int]:
    """Inspect a single document in read-only mode without writing `.temp` artifacts.

    Returns:
        (detail, pages_or_sheets, text_pages, image_only_pages, text_chars, estimated_chunks, ocr_images)
    """
    ext = file_path.suffix.lower()
    chunk_size = config.indexing.chunk_size
    chunk_overlap = config.indexing.chunk_overlap

    if ext == ".pdf":
        doc = pymupdf.open(str(file_path))
        try:
            inspection = _inspect_open_pdf(doc, min_chars=config.converter.scanned_page_min_chars)
            text_chars = 0
            text_chunks = 0
            embedded_images = 0

            for page_index, page_info in enumerate(inspection.pages):
                if page_info.text:
                    text_chars += len(page_info.text)
                    text_chunks += _estimate_chunks_for_text_len(
                        len(page_info.text), chunk_size, chunk_overlap
                    )
                if page_info.page_type == "text" and config.converter.extract_pdf_embedded_images:
                    page = doc[page_index]
                    try:
                        infos = page.get_image_info(xrefs=True)
                        seen_xrefs: set[int] = set()
                        for info in infos:
                            xref = int(info.get("xref", 0))
                            if (
                                info.get("width", 0) >= _MIN_IMAGE_DIM
                                and info.get("height", 0) >= _MIN_IMAGE_DIM
                                and (xref == 0 or xref not in seen_xrefs)
                            ):
                                if xref:
                                    seen_xrefs.add(xref)
                                embedded_images += 1
                    except Exception:
                        embedded_images += len({img[0] for img in page.get_images(full=True)})

            scanned_images = inspection.image_only_pages if config.converter.render_scanned_pdf_pages else 0
            ocr_images = scanned_images + embedded_images
            ocr_chunks = (
                (math.ceil(scanned_images * 1.5) + embedded_images) if config.ocr.enabled else 0
            )
            est_chunks = text_chunks + ocr_chunks

            parts = [f"{inspection.text_pages} text"]
            if inspection.image_only_pages:
                parts.append(f"{inspection.image_only_pages} scan")
            if inspection.empty_pages:
                parts.append(f"{inspection.empty_pages} empty")
            if embedded_images:
                parts.append(f"{embedded_images} embedded img")
            detail = f"PDF {inspection.pdf_type} ({', '.join(parts)})"
            return (
                detail,
                inspection.total_pages,
                inspection.text_pages,
                inspection.image_only_pages,
                text_chars,
                est_chunks,
                ocr_images,
            )
        finally:
            doc.close()

    if ext == ".docx":
        doc = DocxDocument(str(file_path))
        text_chars = sum(len(p.text.strip()) + 2 for p in doc.paragraphs if p.text.strip())
        for tbl in doc.tables:
            for row in tbl.rows:
                row_len = sum(len(c.text.strip()) + 3 for c in row.cells)
                if row_len:
                    text_chars += row_len + 2

        rids: set[str] = set()
        for blip in doc.element.body.xpath(".//*[local-name()='blip']"):
            for attr_name, attr_val in blip.attrib.items():
                if attr_name.endswith("embed") and attr_val and attr_val in doc.part.rels:
                    rids.add(attr_val)
        ocr_images = len(rids)
        est_chunks = _estimate_chunks_for_text_len(text_chars, chunk_size, chunk_overlap) + (
            ocr_images if config.ocr.enabled else 0
        )
        detail = f"DOCX ({len(doc.paragraphs)} paras, {len(doc.tables)} tables"
        if ocr_images:
            detail += f", {ocr_images} img"
        detail += ")"
        return (detail, 1, 1, 0, text_chars, est_chunks, ocr_images)

    if ext == ".doc":
        file_size = file_path.stat().st_size
        est_chars = max(200, int(file_size * 0.35))
        est_chunks = _estimate_chunks_for_text_len(est_chars, chunk_size, chunk_overlap)
        return ("Legacy .doc (size estimate)", 1, 1, 0, est_chars, est_chunks, 0)

    if ext == ".xlsx":
        wb = load_workbook(filename=str(file_path), read_only=True, data_only=True)
        try:
            sheet_count = len(wb.sheetnames)
            total_rows = 0
            total_chars = 0
            total_chunks = 0
            for sheet_name in wb.sheetnames:
                ws = wb[sheet_name]
                sheet_chars = 0
                for row in ws.iter_rows(values_only=True):
                    vals = [str(c).strip() for c in row if c is not None and str(c).strip()]
                    if vals:
                        total_rows += 1
                        # Approximate GFM table row width: `| col1 | col2 |`
                        sheet_chars += sum(len(v) for v in vals) + len(vals) * 3 + 3
                total_chars += sheet_chars
                total_chunks += _estimate_chunks_for_text_len(sheet_chars, chunk_size, chunk_overlap)
        finally:
            wb.close()

        ocr_images = _count_xlsx_embedded_images(file_path)
        if config.ocr.enabled:
            total_chunks += ocr_images
        detail = f"XLSX ({sheet_count} sheets, {total_rows} rows"
        if ocr_images:
            detail += f", {ocr_images} img"
        detail += ")"
        return (detail, sheet_count, sheet_count, 0, total_chars, total_chunks, ocr_images)

    if ext == ".xls":
        try:
            import xlrd  # type: ignore[import-not-found]

            book = xlrd.open_workbook(str(file_path))
            sheet_count = book.nsheets
            total_chars = 0
            total_chunks = 0
            total_rows = 0
            for sheet in book.sheets():
                sheet_chars = 0
                for r in range(sheet.nrows):
                    vals = [str(sheet.cell_value(r, c)).strip() for c in range(sheet.ncols)]
                    non_empty = [v for v in vals if v]
                    if non_empty:
                        total_rows += 1
                        sheet_chars += sum(len(v) for v in non_empty) + len(non_empty) * 3 + 3
                total_chars += sheet_chars
                total_chunks += _estimate_chunks_for_text_len(sheet_chars, chunk_size, chunk_overlap)
            return (f"XLS ({sheet_count} sheets, {total_rows} rows)", sheet_count, sheet_count, 0, total_chars, total_chunks, 0)
        except ImportError:
            file_size = file_path.stat().st_size
            est_chars = max(200, int(file_size * 0.45))
            est_chunks = _estimate_chunks_for_text_len(est_chars, chunk_size, chunk_overlap)
            return ("Legacy .xls (size estimate; xlrd not installed)", 1, 1, 0, est_chars, est_chunks, 0)

    if ext == ".pptx":
        prs = Presentation(str(file_path))
        slide_count = len(prs.slides)
        total_chars = 0
        total_chunks = 0
        table_count = 0
        ocr_images = 0

        for slide in prs.slides:
            slide_chars = 0
            seen_img_hashes: set[str] = set()
            for shape in _iter_shapes(slide.shapes):
                if getattr(shape, "has_table", False):
                    table_count += 1
                    for row in shape.table.rows:
                        row_len = sum(len(c.text.strip()) + 3 for c in row.cells)
                        if row_len:
                            slide_chars += row_len + 3
                elif getattr(shape, "shape_type", None) == MSO_SHAPE_TYPE.PICTURE:
                    try:
                        img = shape.image
                        img_ext = (img.ext or "png").lower().replace("jpeg", "jpg")
                        if img_ext not in _RASTER_IMAGE_EXTS:
                            continue
                        try:
                            w, h = img.size
                            if w < _MIN_IMAGE_DIM or h < _MIN_IMAGE_DIM:
                                continue
                        except Exception:
                            pass
                        digest = hashlib.sha1(img.blob).hexdigest()
                        if digest not in seen_img_hashes:
                            seen_img_hashes.add(digest)
                            ocr_images += 1
                    except Exception:
                        pass
                elif getattr(shape, "has_text_frame", False):
                    slide_chars += sum(
                        len(p.text.strip()) + 2 for p in shape.text_frame.paragraphs if p.text.strip()
                    )

            try:
                if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None:
                    notes = slide.notes_slide.notes_text_frame.text.strip()
                    if notes:
                        slide_chars += len(notes) + 24
            except Exception:
                pass

            total_chars += slide_chars
            total_chunks += _estimate_chunks_for_text_len(slide_chars, chunk_size, chunk_overlap)

        if config.ocr.enabled:
            total_chunks += ocr_images
        detail = f"PPTX ({slide_count} slides"
        if table_count:
            detail += f", {table_count} tables"
        if ocr_images:
            detail += f", {ocr_images} img"
        detail += ")"
        return (detail, slide_count, slide_count, 0, total_chars, total_chunks, ocr_images)

    if ext == ".ppt":
        file_size = file_path.stat().st_size
        est_slides = max(1, round(file_size / 80_000))
        est_chars = max(200, int(file_size * 0.25))
        est_chunks = _estimate_chunks_for_text_len(est_chars, chunk_size, chunk_overlap)
        return (f"Legacy .ppt (size estimate, ~{est_slides} slides)", est_slides, est_slides, 0, est_chars, est_chunks, 0)

    if ext in {".txt", ".md"}:
        text = file_path.read_text(encoding="utf-8", errors="replace")
        line_count = len(text.splitlines())
        text_chars = len(text)
        est_chunks = _estimate_chunks_for_text_len(text_chars, chunk_size, chunk_overlap)
        kind = "Markdown" if ext == ".md" else "Text"
        return (f"{kind} ({line_count} lines)", 1, 1, 0, text_chars, est_chunks, 0)

    # Generic fallback for custom extensions
    file_size = file_path.stat().st_size
    est_chars = max(100, int(file_size * 0.5))
    est_chunks = _estimate_chunks_for_text_len(est_chars, chunk_size, chunk_overlap)
    return (f"{ext.lstrip('.').upper()} (size estimate)", 1, 1, 0, est_chars, est_chunks, 0)


def _build_baseline_profile(config: AppConfig) -> RuntimeProfile:
    """Create hardware-calibrated baseline throughput estimates for CPU or CUDA."""
    cpu_count = os.cpu_count() or 4
    cuda_detected = shutil.which("nvidia-smi") is not None
    # Gentle thread-count scaling relative to an 8-thread baseline
    cpu_factor = min(2.0, max(0.5, 8.0 / max(2, cpu_count)))

    if config.llm.device == "cuda":
        prompt_tps = 1500.0
        gen_tps = 160.0
    else:
        prompt_tps = 150.0 / cpu_factor
        gen_tps = 32.0 / cpu_factor

    ocr_engine = (config.ocr.engine or "rapidocr").strip().lower()
    if ocr_engine in ("rapidocr", "auto"):
        if config.ocr.device == "cuda":
            ocr_init = 0.8
            ocr_per_img = 0.25
        else:
            from doc_rag.ocr.paddle_ocr import resolve_ocr_workers

            ocr_init = 0.8
            eff_workers = resolve_ocr_workers(config.ocr)
            parallel_gain = min(2.2, 1.0 + 0.35 * max(0, eff_workers - 1))
            ocr_per_img = (0.95 * cpu_factor) / parallel_gain
    else:
        if config.ocr.device == "cuda":
            ocr_init = 4.0 if config.ocr.use_structure_v3 else 2.0
            ocr_per_img = 1.5 if config.ocr.use_structure_v3 else 0.6
        else:
            ocr_init = 8.0 if config.ocr.use_structure_v3 else 4.0
            ocr_per_img = (7.5 if config.ocr.use_structure_v3 else 3.0) * cpu_factor

    emb_provider = config.embedding.provider
    if emb_provider == "hash":
        emb_sec = 0.0005
    elif emb_provider == "fastembed":
        emb_sec = 0.02 if config.llm.device == "cuda" else 0.04 * cpu_factor
    elif emb_provider == "sentence-transformers":
        emb_sec = 0.015 if config.llm.device == "cuda" else 0.08 * cpu_factor
    else:
        emb_sec = 0.015 if config.llm.device == "cuda" else 0.12 * cpu_factor

    return RuntimeProfile(
        llm_device=config.llm.device,
        ocr_device=config.ocr.device,
        ocr_engine=ocr_engine,
        cpu_count=cpu_count,
        cuda_detected=cuda_detected,
        prompt_tokens_per_sec=prompt_tps,
        gen_tokens_per_sec=gen_tps,
        embedding_provider_effective=emb_provider,
        embedding_sec_per_text=emb_sec,
        ocr_init_seconds=ocr_init,
        ocr_sec_per_image=ocr_per_img,
    )


def _probe_runtime_profile(
    profile: RuntimeProfile,
    config: AppConfig,
    need_llm: bool,
    need_embedding: bool,
    llm_client: LLMClient | None = None,
    embedding_client: EmbeddingClient | None = None,
    probe_enabled: bool = True,
) -> RuntimeProfile:
    """Check LLM availability and optionally run a tiny micro-probe to measure real speed."""
    if not probe_enabled:
        profile.notes.append("Live server probe skipped (--no-probe); using hardware baseline rates.")
        return profile

    profile.probe_attempted = True
    owns_llm = llm_client is None
    client = llm_client or LLMClient(config.llm)
    try:
        ok, msg = client.health_check()
        profile.llm_online = ok
        profile.llm_status_message = msg

        if not ok:
            if need_llm:
                profile.notes.append(
                    f"LLM backend is currently offline ({msg}). Estimates assume the configured "
                    f"{config.llm.device.upper()} LLM will be running; if indexed while offline, "
                    "KG extraction and embeddings will fall back to fast local heuristics."
                )
            return profile

        if need_llm and config.llm.backend == "llama-server":
            try:
                t0 = time.perf_counter()
                resp = client.chat(
                    messages=[
                        {"role": "system", "content": "Return compact JSON only."},
                        {
                            "role": "user",
                            "content": 'Extract entities as JSON: "Acme Corp launched CloudGuard in 2026."',
                        },
                    ],
                    temperature=0.0,
                    max_tokens=48,
                )
                elapsed = max(0.01, time.perf_counter() - t0)
                timings = resp.raw.get("timings") if isinstance(resp.raw, dict) else None
                usage = resp.raw.get("usage") if isinstance(resp.raw, dict) else None

                if isinstance(timings, dict) and timings.get("predicted_per_second"):
                    gen_tps = float(timings["predicted_per_second"])
                    prompt_tps = float(timings.get("prompt_per_second") or (gen_tps * 4.5))
                    if gen_tps > 0.5:
                        profile.gen_tokens_per_sec = gen_tps
                        profile.prompt_tokens_per_sec = max(1.0, prompt_tps)
                        profile.probed_llm = True
                else:
                    comp_tokens = 0
                    if isinstance(usage, dict) and usage.get("completion_tokens"):
                        comp_tokens = int(usage["completion_tokens"])
                    if comp_tokens <= 0:
                        comp_tokens = max(8, int(len(resp.content) / _CHARS_PER_TOKEN))
                    gen_tps = comp_tokens / elapsed
                    if gen_tps > 0.5:
                        profile.gen_tokens_per_sec = gen_tps
                        profile.prompt_tokens_per_sec = max(gen_tps * 4.0, 20.0)
                        profile.probed_llm = True
            except Exception as exc:
                logger.debug("LLM speed probe skipped due to error: %s", exc)
    finally:
        if owns_llm:
            client.close()

    if need_embedding and config.embedding.provider == "llama-server":
        owns_emb = embedding_client is None
        emb = embedding_client or EmbeddingClient(config.embedding)
        try:
            url = f"{config.embedding.base_url.rstrip('/')}/embeddings"
            headers = {"Content-Type": "application/json"}
            if config.embedding.api_key:
                headers["Authorization"] = f"Bearer {config.embedding.api_key}"
            t0 = time.perf_counter()
            resp = emb._http.post(
                url,
                json={"model": config.embedding.model, "input": ["Benchmark embedding speed sample text."]},
                headers=headers,
                timeout=5.0,
            )
            elapsed = max(0.001, time.perf_counter() - t0)
            if resp.status_code == 200 and (resp.json().get("data") or []):
                profile.embedding_sec_per_text = elapsed
                profile.probed_embedding = True
            elif config.embedding.fallback_to_hash:
                profile.embedding_provider_effective = "hash (fallback)"
                profile.embedding_sec_per_text = 0.0005
                profile.notes.append(
                    "llama-server /v1/embeddings endpoint is not active; indexing will fall back to fast local hash embeddings."
                )
        except Exception:
            if config.embedding.fallback_to_hash and profile.llm_online:
                profile.embedding_provider_effective = "hash (fallback)"
                profile.embedding_sec_per_text = 0.0005
        finally:
            if owns_emb:
                emb.close()

    return profile


def _estimate_conversion_seconds(
    file_ext: str,
    text_pages: int,
    image_only_pages: int,
    pages_or_sheets: int,
    text_chars: int,
    config: AppConfig,
) -> float:
    if file_ext == ".pdf":
        render_sec = (0.25 * image_only_pages) if config.converter.render_scanned_pdf_pages else 0.0
        return 0.05 + (0.12 * text_pages) + render_sec
    if file_ext in {".doc", ".ppt"}:
        return 2.0 + (0.000004 * text_chars)
    if file_ext == ".docx":
        return 0.05 + (0.000003 * text_chars)
    if file_ext == ".pptx":
        return 0.05 + (0.015 * pages_or_sheets) + (0.000003 * text_chars)
    if file_ext in {".xlsx", ".xls"}:
        return 0.05 + (0.02 * pages_or_sheets) + (0.000005 * text_chars)
    return 0.005 + (0.000001 * text_chars)


def _estimate_ocr_per_image_seconds(profile: RuntimeProfile, config: AppConfig) -> float:
    if not config.ocr.enabled:
        return 0.0
    total = profile.ocr_sec_per_image
    llm_ocr_active = config.ocr.use_llm_tool_calling and (
        profile.llm_online or not profile.probe_attempted
    )
    if llm_ocr_active:
        llm_ocr_sec = (
            (_OCR_TOOL_PROMPT_TOKENS / max(1.0, profile.prompt_tokens_per_sec))
            + (_OCR_TOOL_COMPLETION_TOKENS / max(1.0, profile.gen_tokens_per_sec))
            + 0.10
        )
        total += llm_ocr_sec
    return total


def _estimate_kg_per_chunk_seconds(
    profile: RuntimeProfile,
    config: AppConfig,
    avg_chunk_chars: float,
) -> float:
    if not config.indexing.extract_kg_with_llm:
        return 0.002
    compact = config.indexing.kg_compact_schema
    prompt_base = _KG_PROMPT_TOKENS_BASE_COMPACT if compact else _KG_PROMPT_TOKENS_BASE
    comp_avg = _KG_COMPLETION_TOKENS_COMPACT if compact else _KG_COMPLETION_TOKENS_AVG
    prompt_tokens = prompt_base + (min(avg_chunk_chars, 2500.0) / _CHARS_PER_TOKEN)
    return (
        (prompt_tokens / max(1.0, profile.prompt_tokens_per_sec))
        + (comp_avg / max(1.0, profile.gen_tokens_per_sec))
        + 0.05
    )


def _estimate_file_kg_seconds(
    profile: RuntimeProfile,
    config: AppConfig,
    estimated_chunks: int,
    avg_chunk_chars: float,
    file_ext: str,
) -> float:
    """Estimate file KG extraction duration accounting for batching, compact schema,
    smart heuristic routing, and parallel LLM slots."""
    if estimated_chunks <= 0:
        return 0.0
    idx_cfg = config.indexing
    if not idx_cfg.extract_kg_with_llm:
        return estimated_chunks * 0.002

    # Optimization 3: smart routing bypasses LLM for very short or table-dominant chunks
    llm_chunks = estimated_chunks
    if idx_cfg.kg_smart_routing:
        if avg_chunk_chars < idx_cfg.kg_min_chunk_chars:
            llm_chunks = 0
        elif idx_cfg.kg_skip_tables and file_ext in {".xlsx", ".xls"}:
            llm_chunks = round(estimated_chunks * 0.15)

    heuristic_chunks = max(0, estimated_chunks - llm_chunks)
    heuristic_sec = heuristic_chunks * 0.002
    if llm_chunks <= 0:
        return heuristic_sec

    # Optimization 1: batching adjacent chunks into one KG LLM call
    avg_net_chars = max(140.0, avg_chunk_chars - (idx_cfg.chunk_overlap * 0.5))
    if idx_cfg.kg_batch_chars > 0 and idx_cfg.kg_batch_max_chunks > 1:
        chunks_per_batch = min(
            float(idx_cfg.kg_batch_max_chunks),
            max(1.0, float(idx_cfg.kg_batch_chars) / avg_net_chars),
        )
        llm_batches = max(1, math.ceil(llm_chunks / chunks_per_batch))
        actual_chunks_per_batch = llm_chunks / llm_batches
        batch_input_chars = min(float(idx_cfg.kg_batch_chars), avg_net_chars * actual_chunks_per_batch)
    else:
        llm_batches = llm_chunks
        actual_chunks_per_batch = 1.0
        batch_input_chars = min(2500.0, avg_chunk_chars)

    # Optimization 2: compact schema reduces generated output tokens substantially
    compact = idx_cfg.kg_compact_schema
    prompt_base = _KG_PROMPT_TOKENS_BASE_COMPACT if compact else _KG_PROMPT_TOKENS_BASE
    comp_base = _KG_COMPLETION_TOKENS_COMPACT if compact else _KG_COMPLETION_TOKENS_AVG
    comp_tokens = comp_base * (1.0 + 0.18 * max(0.0, actual_chunks_per_batch - 1.0))
    if compact:
        comp_tokens = min(comp_tokens, float(idx_cfg.kg_max_tokens) * 0.85)

    prompt_tokens = prompt_base + (batch_input_chars / _CHARS_PER_TOKEN)
    per_batch_sec = (
        (prompt_tokens / max(1.0, profile.prompt_tokens_per_sec))
        + (comp_tokens / max(1.0, profile.gen_tokens_per_sec))
        + 0.05
    )
    total_llm_sec = llm_batches * per_batch_sec

    # Optimization 4: parallel continuous batching speedup (primarily on GPU)
    workers = idx_cfg.effective_kg_concurrency(config.llm)
    if workers > 1 and llm_batches > 1:
        if config.llm.device == "cuda":
            speedup = min(float(llm_batches), 1.0 + 0.55 * (workers - 1))
        else:
            speedup = min(float(llm_batches), 1.0 + 0.10 * min(workers - 1, 2))
        total_llm_sec /= speedup

    return heuristic_sec + total_llm_sec


def estimate_index_time(
    folder: Path,
    config: AppConfig,
    *,
    force: bool = False,
    probe: bool = True,
    llm_client: LLMClient | None = None,
    embedding_client: EmbeddingClient | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> IndexCheckEstimate:
    """Inspect a folder in read-only mode and estimate total `doc_rag index` processing time."""
    t_start = time.perf_counter()
    root = folder.expanduser().resolve()
    files = discover_documents(root, config.converter.extensions)
    db_exists, existing_hashes = load_existing_hashes_readonly(config.paths.db_path)

    file_estimates: list[FileCheckEstimate] = []
    for file_path in files:
        key = normalize_file_path(file_path)
        file_size = file_path.stat().st_size
        ext = file_path.suffix.lower()

        try:
            current_hash = compute_file_hash(file_path)
            if not force and existing_hashes.get(key) == current_hash:
                file_estimates.append(
                    FileCheckEstimate(
                        file_path=key,
                        file_name=file_path.name,
                        file_ext=ext,
                        file_size=file_size,
                        status="unchanged",
                        detail="Unchanged (SHA-256 matches index)",
                    )
                )
                continue

            if key in existing_hashes:
                status: FileCheckStatus = "force_reindex" if (force and existing_hashes.get(key) == current_hash) else "modified"
            else:
                status = "new"

            if on_progress:
                on_progress(f"Inspecting: {file_path.name}")

            (
                detail,
                pages_or_sheets,
                text_pages,
                image_only_pages,
                text_chars,
                est_chunks,
                ocr_images,
            ) = _inspect_file_workload(file_path, config)

            file_estimates.append(
                FileCheckEstimate(
                    file_path=key,
                    file_name=file_path.name,
                    file_ext=ext,
                    file_size=file_size,
                    status=status,
                    detail=detail,
                    pages_or_sheets=pages_or_sheets,
                    text_pages=text_pages,
                    image_only_pages=image_only_pages,
                    text_chars=text_chars,
                    estimated_chunks=est_chunks,
                    ocr_images=ocr_images,
                )
            )
        except Exception as exc:
            logger.debug("Inspection failed for %s: %s", file_path, exc)
            file_estimates.append(
                FileCheckEstimate(
                    file_path=key,
                    file_name=file_path.name,
                    file_ext=ext,
                    file_size=file_size,
                    status="error",
                    detail="Failed to inspect file",
                    error=str(exc),
                )
            )

    active_files = [f for f in file_estimates if f.status in ("new", "modified", "force_reindex")]
    total_chunks = sum(f.estimated_chunks for f in active_files)
    total_ocr_images = sum(f.ocr_images for f in active_files)

    need_llm = (config.indexing.extract_kg_with_llm and total_chunks > 0) or (
        config.ocr.enabled and config.ocr.use_llm_tool_calling and total_ocr_images > 0
    )
    need_embedding = total_chunks > 0

    profile = _build_baseline_profile(config)
    if active_files:
        if on_progress and probe:
            on_progress("Checking LLM/embedding server speed...")
        profile = _probe_runtime_profile(
            profile=profile,
            config=config,
            need_llm=need_llm,
            need_embedding=need_embedding,
            llm_client=llm_client,
            embedding_client=embedding_client,
            probe_enabled=probe,
        )

    ocr_per_img_sec = _estimate_ocr_per_image_seconds(profile, config)

    # Calculate per-file stage durations
    for fe in active_files:
        fe.conversion_seconds = _estimate_conversion_seconds(
            file_ext=fe.file_ext,
            text_pages=fe.text_pages,
            image_only_pages=fe.image_only_pages,
            pages_or_sheets=fe.pages_or_sheets,
            text_chars=fe.text_chars,
            config=config,
        )
        fe.ocr_seconds = fe.ocr_images * ocr_per_img_sec if config.ocr.enabled else 0.0
        avg_chunk_chars = (
            min(float(config.indexing.chunk_size), fe.text_chars / max(1, fe.estimated_chunks))
            if fe.text_chars > 0
            else float(config.indexing.chunk_size) * 0.75
        )
        fe.kg_seconds = _estimate_file_kg_seconds(
            profile=profile,
            config=config,
            estimated_chunks=fe.estimated_chunks,
            avg_chunk_chars=max(40.0, avg_chunk_chars),
            file_ext=fe.file_ext,
        )
        # Indexer embeds chunks + unique entities (~2.5 unique entities per chunk on average)
        embed_inputs = fe.estimated_chunks * 3.0
        fe.embedding_seconds = embed_inputs * profile.embedding_sec_per_text
        fe.db_seconds = 0.05 + (fe.estimated_chunks * 0.006)
        fe.total_seconds = (
            fe.conversion_seconds
            + fe.ocr_seconds
            + fe.kg_seconds
            + fe.embedding_seconds
            + fe.db_seconds
        )

    conversion_total = sum(f.conversion_seconds for f in active_files)
    ocr_work_total = sum(f.ocr_seconds for f in active_files)
    ocr_init_total = profile.ocr_init_seconds if (config.ocr.enabled and total_ocr_images > 0) else 0.0
    kg_total = sum(f.kg_seconds for f in active_files)
    emb_work_total = sum(f.embedding_seconds for f in active_files)
    emb_init_total = (
        1.5 if (profile.embedding_provider_effective == "fastembed" and total_chunks > 0) else 0.0
    )
    db_total = sum(f.db_seconds for f in active_files)
    # Small constant hashing overhead for skipped files (~2ms/file)
    skip_hash_sec = sum(1 for f in file_estimates if f.status == "unchanged") * 0.002

    expected_total = (
        conversion_total
        + ocr_init_total
        + ocr_work_total
        + kg_total
        + emb_init_total
        + emb_work_total
        + db_total
        + skip_hash_sec
    )

    # What-if estimates for actionable CLI tips
    heuristic_kg_total = total_chunks * 0.002
    without_llm_kg_total = (
        expected_total - kg_total + heuristic_kg_total
        if config.indexing.extract_kg_with_llm
        else expected_total
    )
    without_ocr_total = (
        max(0.0, expected_total - ocr_init_total - ocr_work_total)
        if config.ocr.enabled
        else expected_total
    )

    # Narrower uncertainty band when live-probed on the running LLM server
    if profile.probed_llm or not need_llm:
        low_total = expected_total * 0.80
        high_total = expected_total * 1.25
    else:
        low_total = expected_total * 0.70
        high_total = expected_total * 1.40

    return IndexCheckEstimate(
        folder=str(root),
        db_path=str(config.paths.db_path),
        db_exists=db_exists,
        force=force,
        ocr_enabled=config.ocr.enabled,
        ocr_llm_tool_calling=config.ocr.use_llm_tool_calling,
        llm_kg_enabled=config.indexing.extract_kg_with_llm,
        embedding_provider=config.embedding.provider,
        runtime=profile,
        files=file_estimates,
        total_discovered=len(file_estimates),
        new_files=sum(1 for f in file_estimates if f.status == "new"),
        modified_files=sum(1 for f in file_estimates if f.status == "modified"),
        force_reindex_files=sum(1 for f in file_estimates if f.status == "force_reindex"),
        unchanged_files=sum(1 for f in file_estimates if f.status == "unchanged"),
        error_files=sum(1 for f in file_estimates if f.status == "error"),
        total_size_bytes=sum(f.file_size for f in file_estimates),
        process_size_bytes=sum(f.file_size for f in active_files),
        total_pages_or_sheets=sum(f.pages_or_sheets for f in active_files),
        total_text_chars=sum(f.text_chars for f in active_files),
        total_estimated_chunks=total_chunks,
        total_ocr_images=total_ocr_images,
        conversion_seconds=conversion_total,
        ocr_init_seconds=ocr_init_total,
        ocr_seconds=ocr_work_total,
        kg_seconds=kg_total,
        embedding_init_seconds=emb_init_total,
        embedding_seconds=emb_work_total,
        db_seconds=db_total,
        estimated_seconds=expected_total,
        estimated_low_seconds=low_total,
        estimated_high_seconds=high_total,
        estimate_without_llm_kg_seconds=without_llm_kg_total,
        estimate_without_ocr_seconds=without_ocr_total,
        inspection_elapsed_seconds=time.perf_counter() - t_start,
    )
