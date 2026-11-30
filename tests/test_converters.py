"""Tests for PDF, DOCX, XLSX, TXT, and MD converters + image extraction."""

from __future__ import annotations

from pathlib import Path

import pymupdf
from docx import Document
from openpyxl import Workbook
from PIL import Image
from pptx import Presentation
from pptx.util import Inches

from doc_rag.config import AppConfig
from doc_rag.converters.pdf_converter import inspect_pdf
from doc_rag.converters.pipeline import convert_single_document
from doc_rag.kg.chunker import chunk_markdown_document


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


def test_convert_pptx_slides_tables_notes_and_image(tmp_path: Path) -> None:
    png_path = _make_sample_png(tmp_path / "slide_diagram.png")
    pptx_path = tmp_path / "roadmap.pptx"

    prs = Presentation()
    # Slide 1: Title + bullet text + speaker notes
    s1 = prs.slides.add_slide(prs.slide_layouts[1])
    s1.shapes.title.text = "2026 Platform Roadmap"
    tf = s1.placeholders[1].text_frame
    tf.text = "Migrate vector search to sqlite-vec"
    p_sub = tf.add_paragraph()
    p_sub.text = "Enable hybrid RRF scoring"
    p_sub.level = 1
    s1.notes_slide.notes_text_frame.text = "Remind stakeholders about Q2 milestone."

    # Slide 2: Title + table + embedded image
    s2 = prs.slides.add_slide(prs.slide_layouts[5])
    s2.shapes.title.text = "Decision Matrix"
    tbl_shape = s2.shapes.add_table(2, 2, Inches(0.5), Inches(1.5), Inches(5.0), Inches(1.5))
    tbl_shape.table.cell(0, 0).text = "Option"
    tbl_shape.table.cell(0, 1).text = "Status"
    tbl_shape.table.cell(1, 0).text = "Local GGUF"
    tbl_shape.table.cell(1, 1).text = "Approved"
    s2.shapes.add_picture(str(png_path), Inches(6.0), Inches(1.5), width=Inches(1.5))
    prs.save(str(pptx_path))

    cfg = AppConfig()
    cfg.paths.temp_dir = tmp_path / ".temp"
    conv = convert_single_document(pptx_path, cfg, root_folder=tmp_path, run_ocr=False)

    assert conv.temp_md_path.exists()
    assert 'label="Slide 1"' in conv.markdown
    assert "## Slide 1: 2026 Platform Roadmap" in conv.markdown
    assert "Migrate vector search to sqlite-vec" in conv.markdown
    assert "- Enable hybrid RRF scoring" in conv.markdown
    assert "### Speaker Notes (Slide 1)" in conv.markdown
    assert "Q2 milestone" in conv.markdown

    assert 'label="Slide 2"' in conv.markdown
    assert "## Slide 2: Decision Matrix" in conv.markdown
    assert "| Option | Status |" in conv.markdown
    assert "| Local GGUF | Approved |" in conv.markdown
    assert len(conv.images) == 1
    assert conv.images[0].location_label == "Slide 2"
    assert conv.images[0].image_path.exists()
    assert conv.images[0].placeholder_token in conv.markdown

    # Verify chunker preserves Slide 1 / Slide 2 position metadata
    chunks = chunk_markdown_document(conv.markdown, pptx_path)
    slide_labels = {c.position.page_or_sheet for c in chunks}
    assert "Slide 1" in slide_labels
    assert "Slide 2" in slide_labels


def test_convert_legacy_ppt_delegates_via_libreoffice_or_errors_cleanly(tmp_path: Path, monkeypatch) -> None:
    # Build a valid pptx that our stubbed legacy converter will return
    sample_pptx = tmp_path / "converted.pptx"
    prs = Presentation()
    s1 = prs.slides.add_slide(prs.slide_layouts[1])
    s1.shapes.title.text = "Legacy Deck"
    s1.placeholders[1].text_frame.text = "Converted from legacy binary .ppt."
    prs.save(str(sample_pptx))

    fake_ppt = tmp_path / "legacy_deck.ppt"
    fake_ppt.write_bytes(b"legacy-ppt-stub")

    from doc_rag.converters import pptx_converter

    monkeypatch.setattr(
        pptx_converter,
        "_convert_legacy_ppt_to_pptx",
        lambda src, work_dir: sample_pptx,
    )
    cfg = AppConfig()
    cfg.paths.temp_dir = tmp_path / ".temp"
    conv = convert_single_document(fake_ppt, cfg, root_folder=tmp_path, run_ocr=False)
    assert "# legacy_deck.ppt" in conv.markdown
    assert "## Slide 1: Legacy Deck" in conv.markdown
    assert "Converted from legacy binary .ppt." in conv.markdown

    # When no converter is available, raise a helpful RuntimeError
    monkeypatch.setattr(pptx_converter, "_convert_legacy_ppt_to_pptx", lambda src, work_dir: None)
    try:
        convert_single_document(fake_ppt, cfg, root_folder=tmp_path, run_ocr=False)
        assert False, "Expected RuntimeError when LibreOffice/PowerPoint is unavailable"
    except RuntimeError as exc:
        assert "LibreOffice" in str(exc)
