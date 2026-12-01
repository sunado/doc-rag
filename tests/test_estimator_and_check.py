"""Tests for read-only indexing time estimation (`estimator.py`) and `doc_rag check` CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pymupdf
from docx import Document
from openpyxl import Workbook
from PIL import Image
from pptx import Presentation
from pptx.util import Inches
from typer.testing import CliRunner

from doc_rag.cli import app
from doc_rag.config import AppConfig
from doc_rag.estimator import (
    estimate_index_time,
    format_bytes,
    format_duration,
)
from doc_rag.indexer import DocumentIndexer
from doc_rag.llm.client import ChatResponse


class StubProbedLLMClient:
    """Simulates a reachable llama-server returning llama.cpp `timings` metadata."""

    def __init__(self, gen_tps: float = 120.0, prompt_tps: float = 900.0) -> None:
        self.gen_tps = gen_tps
        self.prompt_tps = prompt_tps
        self.chat_calls = 0

    def health_check(self) -> tuple[bool, str]:
        return (True, "stub llama-server online")

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ChatResponse:
        self.chat_calls += 1
        return ChatResponse(
            content='{"entities":[{"name":"Acme Corp"}]}',
            raw={
                "timings": {
                    "predicted_per_second": self.gen_tps,
                    "prompt_per_second": self.prompt_tps,
                }
            },
        )

    def close(self) -> None:
        pass


def _create_mixed_folder(folder: Path) -> dict[str, Path]:
    folder.mkdir(parents=True, exist_ok=True)

    # 1. Markdown file
    md_path = folder / "notes.md"
    md_path.write_text("# Architecture\n\n" + ("Detailed architecture line.\n" * 60), encoding="utf-8")

    # 2. XLSX file
    xlsx_path = folder / "metrics.xlsx"
    wb = Workbook()
    ws = wb.active
    ws.title = "Summary"
    ws.append(["Service", "LatencyMs", "Owner"])
    for i in range(1, 25):
        ws.append([f"svc-{i}", str(10 + i), "Platform"])
    wb.save(str(xlsx_path))

    # 3. DOCX with embedded image
    tmp_img = folder / "_embed_tmp.png"
    Image.new("RGB", (64, 64), color=(180, 200, 220)).save(tmp_img)
    docx_path = folder / "spec.docx"
    doc = Document()
    doc.add_heading("Specification", level=1)
    doc.add_paragraph("System design overview with diagram.")
    doc.add_picture(str(tmp_img))
    doc.save(str(docx_path))

    # 4. Mixed PDF: 1 copyable text page + 1 image-only (scanned) page
    pdf_path = folder / "report.pdf"
    pdf = pymupdf.open()
    p1 = pdf.new_page()
    p1.insert_text(
        (72, 72),
        "Quarterly security report. " * 20,
        fontsize=11,
    )
    p2 = pdf.new_page()
    p2.insert_image(pymupdf.Rect(50, 50, 350, 350), filename=str(tmp_img))
    pdf.save(str(pdf_path))
    pdf.close()

    # 5. PPTX with 2 slides, a table, speaker notes, and 1 embedded image
    pptx_path = folder / "deck.pptx"
    prs = Presentation()
    s1 = prs.slides.add_slide(prs.slide_layouts[1])
    s1.shapes.title.text = "Executive Summary"
    s1.placeholders[1].text_frame.text = "Key architecture decisions for 2026."
    s1.notes_slide.notes_text_frame.text = "Presenter notes for slide 1."
    s2 = prs.slides.add_slide(prs.slide_layouts[5])
    s2.shapes.title.text = "Metrics"
    tbl = s2.shapes.add_table(2, 2, Inches(0.5), Inches(1.5), Inches(4.0), Inches(1.2)).table
    tbl.cell(0, 0).text = "KPI"
    tbl.cell(0, 1).text = "Target"
    tbl.cell(1, 0).text = "Latency"
    tbl.cell(1, 1).text = "<100ms"
    s2.shapes.add_picture(str(tmp_img), Inches(5.0), Inches(1.5), width=Inches(1.5))
    prs.save(str(pptx_path))

    tmp_img.unlink()

    return {"md": md_path, "xlsx": xlsx_path, "docx": docx_path, "pdf": pdf_path, "pptx": pptx_path}


def test_format_helpers() -> None:
    assert format_duration(0) == "0s"
    assert format_duration(0.4) == "< 1s"
    assert format_duration(4.25) == "4.2s"
    assert format_duration(75) == "1m 15s"
    assert format_duration(3665) == "1h 1m 5s"
    assert format_bytes(512) == "512 B"
    assert format_bytes(2048) == "2.0 KB"
    assert format_bytes(3 * 1024 * 1024) == "3.0 MB"


def test_estimate_is_readonly_and_accurate_across_modes(tmp_path: Path) -> None:
    parent = tmp_path / "workspace"
    docs_dir = parent / "my_docs"
    _create_mixed_folder(docs_dir)

    cfg = AppConfig()
    cfg.apply_target_sibling_layout(docs_dir)
    cfg.embedding.provider = "hash"
    cfg.indexing.extract_kg_with_llm = True

    # Full pipeline (CPU + LLM KG + OCR)
    est_full = estimate_index_time(docs_dir, cfg, probe=False)

    # Strictly read-only: neither sibling .temp nor sibling .data should be created
    assert not (parent / ".temp").exists()
    assert not (parent / ".data").exists()

    assert est_full.total_discovered == 5
    assert est_full.files_to_process == 5
    assert est_full.new_files == 5
    assert est_full.unchanged_files == 0
    # 1 embedded image in DOCX + 1 scanned page in PDF + 1 embedded image in PPTX = 3 OCR images
    assert est_full.total_ocr_images == 3
    assert est_full.total_estimated_chunks >= 5
    assert est_full.estimated_seconds > 0
    assert est_full.estimated_low_seconds < est_full.estimated_seconds < est_full.estimated_high_seconds
    assert est_full.kg_seconds > 0
    assert est_full.ocr_seconds > 0
    assert est_full.estimate_without_llm_kg_seconds < est_full.estimated_seconds
    assert est_full.estimate_without_ocr_seconds < est_full.estimated_seconds

    # Disabling LLM KG and OCR drastically lowers estimated time
    cfg_fast = AppConfig()
    cfg_fast.apply_target_sibling_layout(docs_dir)
    cfg_fast.embedding.provider = "hash"
    cfg_fast.indexing.extract_kg_with_llm = False
    cfg_fast.ocr.enabled = False
    est_fast = estimate_index_time(docs_dir, cfg_fast, probe=False)
    assert est_fast.ocr_seconds == 0.0
    assert est_fast.ocr_init_seconds == 0.0
    assert est_fast.estimated_seconds < est_full.estimated_seconds * 0.25

    # CUDA device produces faster estimate than CPU baseline
    cfg_cuda = AppConfig()
    cfg_cuda.apply_target_sibling_layout(docs_dir)
    cfg_cuda.embedding.provider = "hash"
    cfg_cuda.indexing.extract_kg_with_llm = True
    cfg_cuda.llm.device = "cuda"
    cfg_cuda.ocr.device = "cuda"
    est_cuda = estimate_index_time(docs_dir, cfg_cuda, probe=False)
    assert est_cuda.estimated_seconds < est_full.estimated_seconds

    # RapidOCR on CPU is faster than PaddleOCR on CPU
    cfg_paddle = AppConfig()
    cfg_paddle.apply_target_sibling_layout(docs_dir)
    cfg_paddle.embedding.provider = "hash"
    cfg_paddle.indexing.extract_kg_with_llm = True
    cfg_paddle.ocr.engine = "paddleocr"
    est_paddle = estimate_index_time(docs_dir, cfg_paddle, probe=False)
    assert est_full.ocr_seconds < est_paddle.ocr_seconds
    assert est_full.ocr_init_seconds < est_paddle.ocr_init_seconds


def test_estimate_respects_existing_hashes_and_force_flag(tmp_path: Path) -> None:
    parent = tmp_path / "workspace"
    docs_dir = parent / "docs"
    files = _create_mixed_folder(docs_dir)

    cfg = AppConfig()
    cfg.apply_target_sibling_layout(docs_dir)
    cfg.embedding.provider = "hash"
    cfg.embedding.dimension = 128
    cfg.indexing.extract_kg_with_llm = False
    cfg.ocr.enabled = False

    # Index the folder first
    with DocumentIndexer(cfg) as indexer:
        summary = indexer.index_folder(docs_dir)
        assert summary.indexed == 5

    # Check again with no changes -> all 5 skipped, ~0s remaining
    est_unchanged = estimate_index_time(docs_dir, cfg, force=False, probe=False)
    assert est_unchanged.db_exists is True
    assert est_unchanged.unchanged_files == 5
    assert est_unchanged.files_to_process == 0
    assert est_unchanged.estimated_seconds < 0.1

    # Modify 1 file and add 1 new file -> 2 to process, 4 unchanged
    files["md"].write_text("# Updated Architecture\n\nNew section added.\n", encoding="utf-8")
    (docs_dir / "extra.txt").write_text("Brand new file to index.\n", encoding="utf-8")
    est_delta = estimate_index_time(docs_dir, cfg, force=False, probe=False)
    assert est_delta.total_discovered == 6
    assert est_delta.new_files == 1
    assert est_delta.modified_files == 1
    assert est_delta.unchanged_files == 4
    assert est_delta.files_to_process == 2

    # With force=True -> all 6 scheduled for processing
    est_force = estimate_index_time(docs_dir, cfg, force=True, probe=False)
    assert est_force.files_to_process == 6
    assert est_force.unchanged_files == 0
    assert est_force.force_reindex_files == 4


def test_live_probe_calibrates_llm_throughput(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "large.txt").write_text("Important system documentation sentence. " * 200, encoding="utf-8")

    cfg = AppConfig()
    cfg.apply_target_sibling_layout(docs_dir)
    cfg.embedding.provider = "hash"
    cfg.indexing.extract_kg_with_llm = True
    cfg.ocr.enabled = False

    slow_stub = StubProbedLLMClient(gen_tps=20.0, prompt_tps=100.0)
    fast_stub = StubProbedLLMClient(gen_tps=200.0, prompt_tps=1500.0)

    est_slow = estimate_index_time(docs_dir, cfg, probe=True, llm_client=slow_stub)  # type: ignore[arg-type]
    est_fast = estimate_index_time(docs_dir, cfg, probe=True, llm_client=fast_stub)  # type: ignore[arg-type]

    assert est_slow.runtime.probed_llm is True
    assert est_fast.runtime.probed_llm is True
    assert slow_stub.chat_calls == 1
    assert fast_stub.chat_calls == 1
    assert est_slow.estimated_seconds > est_fast.estimated_seconds * 4.0


def test_cli_check_command_table_and_json(tmp_path: Path) -> None:
    parent = tmp_path / "ws"
    docs_dir = parent / "docs"
    _create_mixed_folder(docs_dir)

    runner = CliRunner()

    # Table output
    res = runner.invoke(app, ["check", str(docs_dir), "--no-probe"])
    assert res.exit_code == 0, res.stdout
    assert "Index Processing Time Estimate" in res.stdout
    assert "Estimated Time Breakdown by Stage" in res.stdout
    assert "Per-File Breakdown" in res.stdout
    assert not (parent / ".temp").exists()
    assert not (parent / ".data").exists()

    # JSON output
    res_json = runner.invoke(
        app,
        ["check", str(docs_dir), "--no-probe", "--device", "cuda", "--no-llm-kg", "--json"],
    )
    assert res_json.exit_code == 0, res_json.stdout
    payload = json.loads(res_json.stdout)
    assert payload["counts"]["total_discovered"] == 5
    assert payload["counts"]["files_to_process"] == 5
    assert payload["counts"]["total_ocr_images"] == 3
    assert payload["options"]["llm_kg_enabled"] is False
    assert payload["runtime"]["llm_device"] == "cuda"
    assert payload["estimated_seconds"]["expected"] > 0

    # Missing folder exits cleanly with non-zero code
    res_missing = runner.invoke(app, ["check", str(tmp_path / "does_not_exist"), "--no-probe"])
    assert res_missing.exit_code == 1
    assert "Error:" in res_missing.stdout
