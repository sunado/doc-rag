"""Tests for PDF, DOCX, XLSX, TXT, and MD converters + image extraction."""

from __future__ import annotations

from pathlib import Path

import pymupdf
from docx import Document
from openpyxl import Workbook
from PIL import Image

from doc_rag.config import AppConfig
from doc_rag.converters.pipeline import convert_single_document


def _make_sample_png(path: Path) -> Path:
    img = Image.new("RGB", (96, 64), color=(240, 240, 255))
    img.save(path, format="PNG")
    return path


def test_convert_pdf_with_text_and_embedded_image(tmp_path: Path) -> None:
    png_path = _make_sample_png(tmp_path / "chart.png")
    pdf_path = tmp_path / "report.pdf"

    doc = pymupdf.open()
    page1 = doc.new_page()
    page1.insert_text((72, 72), "Quarterly Engineering Report for Project Orion.")
    page1.insert_image(pymupdf.Rect(72, 120, 220, 220), filename=str(png_path))
    page2 = doc.new_page()
    page2.insert_text((72, 72), "Page two describes deployment architecture.")
    doc.save(str(pdf_path))
    doc.close()

    cfg = AppConfig()
    cfg.paths.temp_dir = tmp_path / ".temp"
    conv = convert_single_document(pdf_path, cfg, root_folder=tmp_path, run_ocr=False)

    assert conv.temp_md_path.exists()
    assert 'label="Page 1"' in conv.markdown
    assert 'label="Page 2"' in conv.markdown
    assert "Project Orion" in conv.markdown
    assert len(conv.images) == 1
    assert conv.images[0].image_path.exists()


def test_convert_docx_with_table_and_image(tmp_path: Path) -> None:
    png_path = _make_sample_png(tmp_path / "diagram.png")
    docx_path = tmp_path / "spec.docx"

    doc = Document()
    doc.add_heading("System Specification", level=1)
    doc.add_paragraph("MiniCPM5 runs on llama.cpp with 4-bit quantization.")
    tbl = doc.add_table(rows=2, cols=2)
    tbl.cell(0, 0).text = "Component"
    tbl.cell(0, 1).text = "Engine"
    tbl.cell(1, 0).text = "Vector DB"
    tbl.cell(1, 1).text = "sqlite-vec"
    doc.add_picture(str(png_path))
    doc.save(str(docx_path))

    cfg = AppConfig()
    cfg.paths.temp_dir = tmp_path / ".temp"
    conv = convert_single_document(docx_path, cfg, root_folder=tmp_path, run_ocr=False)

    assert "System Specification" in conv.markdown
    assert "| Component | Engine |" in conv.markdown
    assert "| Vector DB | sqlite-vec |" in conv.markdown
    assert len(conv.images) == 1
    assert conv.images[0].image_path.exists()


def test_convert_xlsx_sheets_to_markdown_tables(tmp_path: Path) -> None:
    xlsx_path = tmp_path / "metrics.xlsx"
    wb = Workbook()
    ws = wb.active
    ws.title = "Revenue"
    ws.append(["Region", "Q1", "Q2"])
    ws.append(["APAC", 120, 155])
    ws.append(["EMEA", 98, 112])

    ws2 = wb.create_sheet("Notes")
    ws2.append(["Owner", "Status"])
    ws2.append(["Alice", "Verified"])
    wb.save(str(xlsx_path))

    cfg = AppConfig()
    cfg.paths.temp_dir = tmp_path / ".temp"
    conv = convert_single_document(xlsx_path, cfg, root_folder=tmp_path, run_ocr=False)

    assert "Sheet 'Revenue'" in conv.markdown
    assert "| Region | Q1 | Q2 |" in conv.markdown
    assert "| APAC | 120 | 155 |" in conv.markdown
    assert "Sheet 'Notes'" in conv.markdown
    assert "| Alice | Verified |" in conv.markdown


def test_convert_markdown_with_local_image(tmp_path: Path) -> None:
    img_path = _make_sample_png(tmp_path / "table_shot.png")
    md_path = tmp_path / "notes.md"
    md_path.write_text("# Notes\n\n![Sales Table](table_shot.png)\n", encoding="utf-8")

    cfg = AppConfig()
    cfg.paths.temp_dir = tmp_path / ".temp"
    conv = convert_single_document(md_path, cfg, root_folder=tmp_path, run_ocr=False)

    assert len(conv.images) == 1
    assert conv.images[0].image_path.exists()
    assert conv.images[0].placeholder_token in conv.markdown
