"""OCR integration (RapidOCR ONNX Runtime default + optional PaddleOCR) for parsing images into Markdown tables."""

from doc_rag.ocr.paddle_ocr import (
    PaddleOCRService,
    convert_html_tables_in_markdown,
    html_table_to_markdown,
    ocr_boxes_to_markdown,
)

OCRService = PaddleOCRService

__all__ = [
    "OCRService",
    "PaddleOCRService",
    "convert_html_tables_in_markdown",
    "html_table_to_markdown",
    "ocr_boxes_to_markdown",
]
