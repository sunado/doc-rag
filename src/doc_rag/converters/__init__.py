"""Document-to-Markdown converters for doc, docx, pdf, xlsx, xls, ppt, pptx, txt, md."""

from doc_rag.converters.base import (
    ConversionOutput,
    IMAGE_PLACEHOLDER_RE,
    LOC_MARKER_RE,
    compute_file_hash,
    discover_documents,
    doc_slug,
    normalize_file_path,
)
from doc_rag.converters.pdf_converter import (
    PDFInspectionResult,
    PDFPageInspection,
    inspect_pdf,
)
from doc_rag.converters.pipeline import convert_single_document

__all__ = [
    "ConversionOutput",
    "IMAGE_PLACEHOLDER_RE",
    "LOC_MARKER_RE",
    "PDFInspectionResult",
    "PDFPageInspection",
    "compute_file_hash",
    "convert_single_document",
    "discover_documents",
    "doc_slug",
    "inspect_pdf",
    "normalize_file_path",
]
