"""Tests for PDF, DOCX, XLSX, TXT, and MD converters + image extraction."""

from __future__ import annotations

from pathlib import Path

import pymupdf
from docx import Document
from openpyxl import Workbook
from PIL import Image

from doc_rag.config import AppConfig
from doc_rag.converters.pdf_converter import inspect_pdf
from doc_rag.converters.pipeline import convert_single_document


def _make_sample_png(path: Path) -> Path:
    img = Image.new("RGB", (96, 64), color=(240, 240, 255))
    img.save(path, format="PNG")
    return path


def test_convert_pdf_text_type_skips_image_conversion_by_default(tmp_path: Path) -> None:
    png_path = _make_sample_png(tmp_path / "chart.png")
    pdf_path = tmp_path / "report.pdf"

    doc = pymupdf.open()
    page1 = doc.new_page()
    page1.insert_text((72, 72), "Quarterly Engineering Report for Project Orion and Architecture.")
    page1.insert_image(pymupdf.Rect(72, 120, 220, 220), filename=str(png_path))
    page2 = doc.new_page()
    page2.insert_text((72, 72), "Short divider title")
    doc.save(str(pdf_path))
    doc.close()

    inspection = inspect_pdf(pdf_path)
    assert inspection.pdf_type == "text"
    assert inspection.text_pages == 2
    assert inspection.image_only_pages == 0

    cfg = AppConfig()
    cfg.paths.temp_dir = tmp_path / ".temp"
    statuses: list[str] = []
    conv = convert_single_document(
        pdf_path,
        cfg,
        root_folder=tmp_path,
        run_ocr=False,
        on_status=statuses.append,
    )

    assert conv.temp_md_path.exists()
    assert 'label="Page 1"' in conv.markdown
    assert 'label="Page 2"' in conv.markdown
    assert "Project Orion" in conv.markdown
    assert "Short divider title" in conv.markdown
    assert conv.images == []
    assert any("PDF type: text" in s for s in statuses)

    # Opt-in config extracts embedded images on copyable-text pages when requested
    cfg_embed = AppConfig()
    cfg_embed.paths.temp_dir = tmp_path / ".temp_embed"
    cfg_embed.converter.extract_pdf_embedded_images = True
    conv_embed = convert_single_document(pdf_path, cfg_embed, root_folder=tmp_path, run_ocr=False)
    assert len(conv_embed.images) == 1
    assert conv_embed.images[0].image_path.exists()


def test_convert_pdf_image_only_renders_pages_for_ocr(tmp_path: Path) -> None:
    png_path = _make_sample_png(tmp_path / "scan_page.png")
    pdf_path = tmp_path / "scanned.pdf"

    doc = pymupdf.open()
    page1 = doc.new_page()
    page1.insert_image(page1.rect, filename=str(png_path))
    page2 = doc.new_page()
    page2.draw_rect(pymupdf.Rect(72, 72, 300, 200))
    doc.save(str(pdf_path))
    doc.close()

    inspection = inspect_pdf(pdf_path)
    assert inspection.pdf_type == "image_only"
    assert inspection.text_pages == 0
    assert inspection.image_only_pages == 2

    cfg = AppConfig()
    cfg.paths.temp_dir = tmp_path / ".temp"
    conv = convert_single_document(pdf_path, cfg, root_folder=tmp_path, run_ocr=False)

    assert len(conv.images) == 2
    assert all(img.image_path.exists() and img.image_path.suffix == ".png" for img in conv.images)
    assert conv.images[0].location_label == "Page 1"
    assert conv.images[1].location_label == "Page 2"


def test_convert_pdf_mixed_renders_only_image_only_pages(tmp_path: Path) -> None:
    png_path = _make_sample_png(tmp_path / "figure.png")
    pdf_path = tmp_path / "mixed.pdf"

    doc = pymupdf.open()
    # Page 1: copyable text + decorative image -> text page (no image rendered)
    p1 = doc.new_page()
    p1.insert_text(
        (72, 72),
        "Executive summary with full selectable text content for direct extraction without OCR.",
    )
    p1.insert_image(pymupdf.Rect(72, 120, 220, 220), filename=str(png_path))
    # Page 2: scanned / figure-only page -> image_only page (rendered to PNG for OCR)
    p2 = doc.new_page()
    p2.insert_text((72, 72), "Figure 1")
    p2.insert_image(pymupdf.Rect(72, 100, 500, 600), filename=str(png_path))
    # Page 3: completely blank page -> empty (no image rendered)
    doc.new_page()
    doc.save(str(pdf_path))
    doc.close()

    inspection = inspect_pdf(pdf_path)
    assert inspection.pdf_type == "mixed"
    assert inspection.text_pages == 1
    assert inspection.image_only_pages == 1
    assert inspection.empty_pages == 1

    cfg = AppConfig()
    cfg.paths.temp_dir = tmp_path / ".temp"
    conv = convert_single_document(pdf_path, cfg, root_folder=tmp_path, run_ocr=False)

    assert "Executive summary" in conv.markdown
    assert "Figure 1" in conv.markdown
    assert len(conv.images) == 1
    assert conv.images[0].location_label == "Page 2"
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
