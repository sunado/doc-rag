"""PaddleOCR integration for parsing images into Markdown & Markdown tables."""

from doc_rag.ocr.paddle_ocr import (
    PaddleOCRService,
    convert_html_tables_in_markdown,
    html_table_to_markdown,
    ocr_boxes_to_markdown,
)

__all__ = [
    "PaddleOCRService",
    "convert_html_tables_in_markdown",
    "html_table_to_markdown",
    "ocr_boxes_to_markdown",
]
