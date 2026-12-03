"""Tests for PaddleOCR HTML table -> GFM Markdown table and bounding-box grid conversion."""

from pathlib import Path

from PIL import Image, ImageDraw

from doc_rag.config import OCRConfig
from doc_rag.ocr.paddle_ocr import (
    PaddleOCRService,
    assess_ocr_quality,
    convert_html_tables_in_markdown,
    html_table_to_markdown,
    ocr_boxes_to_markdown,
    postprocess_ocr_markdown,
)


def test_html_table_to_markdown_with_colspan_and_rowspan() -> None:
    html = """
    <table>
      <thead>
        <tr><th>Quarter</th><th colspan="2">Metrics</th></tr>
      </thead>
      <tbody>
        <tr><td rowspan="2">Q1</td><td>Revenue</td><td>$120K</td></tr>
        <tr><td>Margin</td><td>42%</td></tr>
      </tbody>
    </table>
    """
    md = html_table_to_markdown(html)
    lines = md.splitlines()
    assert lines[0] == "| Quarter | Metrics |  |"
    assert lines[1] == "| --- | --- | --- |"
    assert "| Q1 | Revenue | $120K |" in lines[2]
    assert "|  | Margin | 42% |" in lines[3]


def test_convert_html_tables_in_markdown() -> None:
    raw = (
        "# Financial Summary\n\n"
        "<table><tr><th>Item</th><th>Value</th></tr>"
        "<tr><td>Budget</td><td>500</td></tr></table>\n\n"
        "Notes below."
    )
    out = convert_html_tables_in_markdown(raw)
    assert "<table" not in out.lower()
    assert "| Item | Value |" in out
    assert "| Budget | 500 |" in out
    assert "Notes below." in out


def test_ocr_boxes_to_markdown_table_layout() -> None:
    # 3 rows x 3 columns bounding boxes
    detections = [
        ([[10, 10], [80, 10], [80, 30], [10, 30]], "Product", 0.99),
        ([[150, 10], [220, 10], [220, 30], [150, 30]], "Units", 0.99),
        ([[300, 10], [380, 10], [380, 30], [300, 30]], "Price", 0.99),
        ([[10, 50], [80, 50], [80, 70], [10, 70]], "Alpha", 0.98),
        ([[150, 50], [220, 50], [220, 70], [150, 70]], "25", 0.98),
        ([[300, 50], [380, 50], [380, 70], [300, 70]], "$10", 0.98),
        ([[10, 90], [80, 90], [80, 110], [10, 110]], "Beta", 0.98),
        ([[150, 90], [220, 90], [220, 110], [150, 110]], "40", 0.98),
        ([[300, 90], [380, 90], [380, 110], [300, 110]], "$15", 0.98),
    ]
    md, has_table = ocr_boxes_to_markdown(detections, prefer_markdown_table=True)
    assert has_table is True
    assert "| Product | Units | Price |" in md
    assert "| Alpha | 25 | $10 |" in md
    assert "| Beta | 40 | $15 |" in md


def test_rapidocr_default_engine_parses_image(tmp_path: Path) -> None:
    cfg = OCRConfig()
    assert cfg.engine == "rapidocr"

    img_path = tmp_path / "sample_text.png"
    img = Image.new("RGB", (480, 120), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((24, 42), "RapidOCR 2026 Ready", fill=(0, 0, 0))
    img.save(img_path)

    svc = PaddleOCRService(cfg)
    result = svc.parse_image_to_markdown(img_path, prefer_markdown_table=True)
    assert result["engine"] in ("rapidocr", "rapidocr_legacy", "rapidocr_server", "rapidocr_server_enhanced", "rapidocr_enhanced")
    assert "RapidOCR" in result["markdown"] or "2026" in result["markdown"]
    assert "quality_score" in result
    assert "mean_confidence" in result


def test_postprocess_ocr_markdown_strips_unclosed_fences_and_deduplicates_tables() -> None:
    corrupted = (
        "```markdown\n"
        "| Col A |  | Col B |\n"
        "| --- | --- | --- |\n"
        "| Risk Management |  | Identity & Access |\n"
        "| Governance |  | Asset Management |\n\n"
        "| Col A |  | Col B |\n"
        "| --- | --- | --- |\n"
        "| Risk Management |  | Identity & Access |\n"
        "| Governance |  | Asset Management |\n"
    )
    cleaned = postprocess_ocr_markdown(corrupted)
    assert "```" not in cleaned
    assert cleaned.count("Risk Management") == 1
    assert "| Col A | Col B |" in cleaned


def test_assess_ocr_quality_flags_low_confidence_for_retry() -> None:
    bad_dets = [
        ([[0, 0], [50, 0], [50, 20], [0, 20]], "blurry", 0.45),
        ([[60, 0], [110, 0], [110, 20], [60, 20]], "text", 0.55),
    ]
    q_bad = assess_ocr_quality(bad_dets, "blurry text", min_confidence=0.82)
    assert q_bad["needs_retry"] is True
    assert any("low_mean_confidence" in issue for issue in q_bad["issues"])

    good_dets = [
        ([[0, 0], [80, 0], [80, 20], [0, 20]], "Security Health Model", 0.98),
        ([[90, 0], [180, 0], [180, 20], [90, 20]], "Risk Management", 0.96),
    ]
    q_good = assess_ocr_quality(good_dets, "Security Health Model | Risk Management", min_confidence=0.82)
    assert q_good["needs_retry"] is False
    assert q_good["score"] > q_bad["score"]


def test_mixed_en_ja_ocr_params_and_quality_scoring() -> None:
    from doc_rag.ocr.paddle_ocr import (
        _resolve_paddleocr_lang,
        _resolve_rapidocr_params,
        assess_ocr_quality,
    )

    for spec in ("auto", "en,ja", "ja,en", "ja", "en"):
        p_fast = _resolve_rapidocr_params(spec, high_accuracy=False, use_gpu=False)
        p_hi = _resolve_rapidocr_params(spec, high_accuracy=True, use_gpu=False)
        assert p_fast["Rec.lang_type"] == "ch"
        assert p_hi["Rec.lang_type"] == "ch"
        assert p_fast["Rec.model_type"] != p_hi["Rec.model_type"]

    assert _resolve_paddleocr_lang("auto") == "ch"
    assert _resolve_paddleocr_lang("en,ja") == "japan"

    mixed_text = "国土交通省：ISO 27001・事業継続計画（BCP）について。"
    q = assess_ocr_quality(
        [([[0, 0], [400, 0], [400, 30], [0, 30]], mixed_text, 0.98)],
        mixed_text,
        image_size=(1200, 1600),
    )
    assert q["needs_retry"] is False
    assert q["issues"] == []


def test_fast_safe_ocr_defaults_and_cover_slide_quality() -> None:
    from doc_rag.ocr.paddle_ocr import (
        _resolve_rapidocr_params,
        resolve_intra_op_threads,
        resolve_ocr_workers,
    )

    cfg = OCRConfig()
    assert cfg.use_llm_tool_calling is False
    assert cfg.use_angle_cls is False
    assert cfg.rapidocr_backend == "auto"

    # Parallel workers auto-resolve on CPU when LLM tool-calling is off, and force 1 when on
    assert resolve_ocr_workers(cfg) >= 1
    assert resolve_ocr_workers(OCRConfig(use_llm_tool_calling=True)) == 1
    assert resolve_ocr_workers(OCRConfig(workers=3)) == 3
    assert resolve_intra_op_threads(OCRConfig(intra_op_threads=2), workers=4) == 2

    p_fast = _resolve_rapidocr_params("auto", high_accuracy=False, use_gpu=False, use_cls=False, intra_threads=4)
    p_retry = _resolve_rapidocr_params("auto", high_accuracy=True, use_gpu=False, use_cls=False, intra_threads=4)
    assert p_fast["Global.use_cls"] is False
    assert p_retry["Global.use_cls"] is True
    assert p_fast["EngineConfig.onnxruntime.intra_op_num_threads"] == 4

    # Clean high-confidence cover slide should not trigger a wasted sparse-text retry
    cover_q = assess_ocr_quality(
        [([[100, 100], [600, 100], [600, 180], [100, 180]], "OWASP Top 10", 0.91)],
        "OWASP Top 10",
        image_size=(4000, 2250),
        min_confidence=0.78,
    )
    assert cover_q["needs_retry"] is False

    # Low-confidence sparse scan should still trigger retry
    blurry_q = assess_ocr_quality(
        [([[100, 100], [600, 100], [600, 180], [100, 180]], "0W4SP T0p", 0.62)],
        "0W4SP T0p",
        image_size=(4000, 2250),
        min_confidence=0.78,
    )
    assert blurry_q["needs_retry"] is True
