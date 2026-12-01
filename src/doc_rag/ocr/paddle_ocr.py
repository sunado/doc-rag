"""OCR image parser (RapidOCR / PaddleOCR) with spatial GFM table reconstruction, post-processing, and quality retry."""

from __future__ import annotations

import logging
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup
from PIL import Image, ImageEnhance, ImageOps

from doc_rag.config import OCRConfig

logger = logging.getLogger(__name__)

_HTML_TABLE_RE = re.compile(r"<table\b[^>]*>.*?</table>", re.IGNORECASE | re.DOTALL)
_CODE_FENCE_OPEN_RE = re.compile(r"^\s*```[A-Za-z0-9_-]*\s*\n?")
_CODE_FENCE_CLOSE_RE = re.compile(r"\n?\s*```\s*$")
_TABLE_SEP_CELL_RE = re.compile(r"^:?-{2,}:?$")
_ALNUM_TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[\u4e00-\u9fff]+")


def _escape_md_cell(text: str) -> str:
    cleaned = " ".join(text.replace("\r", " ").replace("\n", " ").split())
    return cleaned.replace("|", "\\|")


def html_table_to_markdown(html: str) -> str:
    """Convert an HTML <table> (supporting colspan/rowspan) into a GFM Markdown table."""
    soup = BeautifulSoup(html, "html.parser")
    table = soup.find("table")
    if table is None:
        return soup.get_text(" ", strip=True)

    rows = table.find_all("tr")
    if not rows:
        return ""

    # Build a 2D grid resolving rowspan and colspan
    grid: list[list[str]] = []
    occupied: dict[tuple[int, int], str] = {}

    for r_idx, tr in enumerate(rows):
        cells = tr.find_all(["th", "td"])
        row_vals: list[str] = []
        c_idx = 0

        def _flush_occupied() -> None:
            nonlocal c_idx
            while (r_idx, c_idx) in occupied:
                row_vals.append(occupied.pop((r_idx, c_idx)))
                c_idx += 1

        _flush_occupied()
        for cell in cells:
            _flush_occupied()
            text = _escape_md_cell(cell.get_text(" ", strip=True))
            try:
                colspan = max(1, int(cell.get("colspan", 1)))
            except (TypeError, ValueError):
                colspan = 1
            try:
                rowspan = max(1, int(cell.get("rowspan", 1)))
            except (TypeError, ValueError):
                rowspan = 1

            for dc in range(colspan):
                val = text if dc == 0 else ""
                row_vals.append(val)
                if rowspan > 1:
                    for dr in range(1, rowspan):
                        occupied[(r_idx + dr, c_idx + dc)] = ""
            c_idx += colspan

        _flush_occupied()
        if any(v.strip() for v in row_vals):
            grid.append(row_vals)

    if not grid:
        return ""

    max_cols = max(len(r) for r in grid)
    normalized = [r + [""] * (max_cols - len(r)) for r in grid]

    header = normalized[0]
    body = normalized[1:] if len(normalized) > 1 else []

    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * max_cols) + " |",
    ]
    for row in body:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def convert_html_tables_in_markdown(md_text: str) -> str:
    """Replace embedded HTML <table> blocks inside PP-StructureV3 Markdown with GFM tables."""
    if "<table" not in md_text.lower():
        return md_text

    def _repl(match: re.Match[str]) -> str:
        return "\n\n" + html_table_to_markdown(match.group(0)) + "\n\n"

    converted = _HTML_TABLE_RE.sub(_repl, md_text)
    return re.sub(r"\n{3,}", "\n\n", converted).strip()


def _is_table_sep_row(line: str) -> bool:
    stripped = line.strip()
    if not (stripped.startswith("|") and stripped.endswith("|")):
        return False
    cells = [c.strip() for c in stripped.strip("|").split("|")]
    return bool(cells) and all(_TABLE_SEP_CELL_RE.match(c) for c in cells if c) and any("-" in c for c in cells)


def _normalize_gfm_table_block(lines: list[str]) -> list[str]:
    """Normalize a GFM table block: consistent columns, valid separator row, drop all-empty columns."""
    parsed_rows: list[list[str]] = []
    for ln in lines:
        if _is_table_sep_row(ln):
            continue
        raw_cells = ln.strip().strip("|").split("|")
        cells = [" ".join(c.strip().split()) for c in raw_cells]
        if any(cells):
            parsed_rows.append(cells)

    if not parsed_rows:
        return []

    max_cols = max(len(r) for r in parsed_rows)
    padded = [r + [""] * (max_cols - len(r)) for r in parsed_rows]
    non_empty_cols = [c for c in range(max_cols) if any(r[c].strip() for r in padded)]
    if not non_empty_cols:
        return []

    trimmed = [[r[c] for c in non_empty_cols] for r in padded]
    header = trimmed[0]
    body = trimmed[1:]
    out = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * len(header)) + " |",
    ]
    for r in body:
        out.append("| " + " | ".join(r) + " |")
    return out


def postprocess_ocr_markdown(markdown: str) -> str:
    """Clean OCR/LLM Markdown: strip stray/unclosed fences, normalize GFM tables, and deduplicate repeated blocks."""
    text = (markdown or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return ""

    # Strip leading/trailing markdown code fences (including unclosed leading ```markdown)
    if _CODE_FENCE_OPEN_RE.match(text):
        text = _CODE_FENCE_OPEN_RE.sub("", text, count=1)
        text = _CODE_FENCE_CLOSE_RE.sub("", text, count=1)
        text = text.strip()
    # Remove any stray standalone fence lines
    raw_lines = [ln for ln in text.splitlines() if not re.match(r"^\s*```[A-Za-z0-9_-]*\s*$", ln)]

    # Split into contiguous table blocks and text blocks, normalizing each table
    blocks: list[str] = []
    i = 0
    n = len(raw_lines)
    while i < n:
        ln = raw_lines[i]
        stripped = ln.strip()
        if not stripped:
            i += 1
            continue
        if stripped.startswith("|") and stripped.endswith("|") and stripped.count("|") >= 2:
            tlines: list[str] = []
            while i < n:
                s = raw_lines[i].strip()
                if s.startswith("|") and s.endswith("|") and s.count("|") >= 2:
                    tlines.append(s)
                    i += 1
                else:
                    break
            norm_tbl = _normalize_gfm_table_block(tlines)
            if norm_tbl:
                blocks.append("\n".join(norm_tbl))
        else:
            plines: list[str] = []
            while i < n:
                s = raw_lines[i].strip()
                if not s or (s.startswith("|") and s.endswith("|") and s.count("|") >= 2):
                    break
                plines.append(" ".join(s.split()))
                i += 1
            if plines:
                blocks.append("\n".join(plines))

    # Deduplicate consecutive identical or near-identical blocks (e.g. LLM table repetition)
    deduped: list[str] = []
    prev_sig = ""
    for blk in blocks:
        sig = " ".join(_ALNUM_TOKEN_RE.findall(blk.lower()))
        if sig and sig == prev_sig:
            continue
        deduped.append(blk)
        if sig:
            prev_sig = sig

    return "\n\n".join(deduped).strip()


def assess_ocr_quality(
    detections: list[tuple[list[list[float]], str, float]],
    markdown: str,
    *,
    image_size: tuple[int, int] | None = None,
    min_confidence: float = 0.82,
) -> dict[str, Any]:
    """Score OCR extraction quality and determine whether stronger-model retry should trigger."""
    box_count = len(detections)
    clean_md = (markdown or "").strip()
    non_ws_chars = [ch for ch in clean_md if not ch.isspace() and ch not in ("|", "-")]
    char_count = len(non_ws_chars)
    issues: list[str] = []

    if box_count == 0 or char_count < 8:
        issues.append("empty_or_too_short")
        return {
            "score": 0.0,
            "mean_confidence": 0.0,
            "low_conf_ratio": 1.0,
            "char_count": char_count,
            "box_count": box_count,
            "issues": issues,
            "needs_retry": True,
        }

    scores = [max(0.0, min(1.0, float(sc))) for _box, _txt, sc in detections]
    mean_conf = sum(scores) / len(scores)
    low_conf_cnt = sum(1 for s in scores if s < 0.70)
    low_conf_ratio = low_conf_cnt / len(scores)

    alnum_chars = sum(1 for ch in non_ws_chars if ch.isalnum() or ("\u4e00" <= ch <= "\u9fff"))
    punct_ok = sum(1 for ch in non_ws_chars if ch in ".,:;!?()[]'\"/-&%$@#+=*<>\\")
    garbled_chars = max(0, char_count - alnum_chars - punct_ok)
    garbled_ratio = garbled_chars / max(1, char_count)

    if mean_conf < min_confidence:
        issues.append(f"low_mean_confidence({mean_conf:.2f}<{min_confidence:.2f})")
    if low_conf_ratio > 0.25:
        issues.append(f"high_low_conf_ratio({low_conf_ratio:.2f})")
    if garbled_ratio > 0.20:
        issues.append(f"high_garbled_ratio({garbled_ratio:.2f})")

    if image_size is not None:
        w, h = image_size
        if (w * h) >= 400_000 and char_count < 25:
            issues.append(f"sparse_text_for_large_image({char_count}chars)")

    # Composite quality score in [0, 1] rewarding confidence, completeness, and clean text
    completeness = min(1.0, char_count / 120.0)
    quality_score = (
        0.55 * mean_conf
        + 0.20 * (1.0 - low_conf_ratio)
        + 0.15 * (1.0 - min(1.0, garbled_ratio * 2.5))
        + 0.10 * completeness
    )

    return {
        "score": round(quality_score, 4),
        "mean_confidence": round(mean_conf, 4),
        "low_conf_ratio": round(low_conf_ratio, 4),
        "char_count": char_count,
        "box_count": box_count,
        "issues": issues,
        "needs_retry": bool(issues),
    }


def _infer_column_bands(
    rows: list[list[dict[str, float | str]]],
    median_h: float,
) -> list[tuple[float, float]]:
    """Infer horizontal column bands [(x_start, x_end), ...] supporting both left- and center-aligned tables.

    Uses 1D horizontal coverage projection with gutter detection so occasional wide footer/banner
    lines do not bridge distinct table columns.
    """
    all_boxes = [it for row in rows for it in row]
    if not all_boxes:
        return []
    global_min = min(float(it["x_min"]) for it in all_boxes)
    global_max = max(float(it["x_max"]) for it in all_boxes)
    total_span = max(1.0, global_max - global_min)

    # Prefer boxes from dense multi-cell rows (>=3 cells when present, else >=2)
    dense_rows = [r for r in rows if len(r) >= 3]
    source_rows = dense_rows if len(dense_rows) >= 2 else [r for r in rows if len(r) >= 2]
    if not source_rows:
        source_rows = rows

    # Filter out wide spanning titles/bullets that bridge multiple columns
    max_cell_ratio = 0.40 if dense_rows else 0.52
    col_boxes = [
        it
        for row in source_rows
        for it in row
        if (float(it["x_max"]) - float(it["x_min"])) <= total_span * max_cell_ratio
    ]
    if len(col_boxes) < 4:
        col_boxes = [
            it
            for row in source_rows
            for it in row
            if (float(it["x_max"]) - float(it["x_min"])) <= total_span * 0.55
        ] or all_boxes

    # 1D coverage histogram (200 bins across total_span) to find column peaks separated by low-density gutters
    n_bins = 200
    cov = [0] * n_bins
    for it in col_boxes:
        x0 = float(it["x_min"])
        x1 = float(it["x_max"])
        inset = min(14.0, (x1 - x0) * 0.07)
        b0 = max(0, min(n_bins - 1, int(((x0 + inset) - global_min) / total_span * n_bins)))
        b1 = max(b0, min(n_bins - 1, int(((x1 - inset) - global_min) / total_span * n_bins)))
        for b in range(b0, b1 + 1):
            cov[b] += 1

    # Gutter threshold: 0 first (clean whitespace gaps), then small thresholds when 1-2 footer/chevron rows bridge columns
    max_cov = max(cov) if cov else 0
    max_thr = min(3, max_cov // 4) if max_cov >= 4 else 0
    thresholds = list(range(0, max_thr + 1))
    best_bands: list[tuple[float, float]] = []
    for thr in thresholds:
        bands: list[tuple[float, float]] = []
        in_band = False
        start_b = 0
        for b, c in enumerate(cov):
            if c > thr and not in_band:
                in_band = True
                start_b = b
            elif c <= thr and in_band:
                in_band = False
                x_s = global_min + (start_b / n_bins) * total_span
                x_e = global_min + (b / n_bins) * total_span
                bands.append((x_s, x_e))
        if in_band:
            x_s = global_min + (start_b / n_bins) * total_span
            bands.append((x_s, global_max))

        if 2 <= len(bands) <= 12:
            # Prefer the split that matches typical multi-cell row column count best
            if not best_bands or len(bands) > len(best_bands):
                best_bands = bands
            if len(best_bands) >= max(2, min(6, max(len(r) for r in source_rows))):
                break

    if 2 <= len(best_bands) <= 12:
        return best_bands

    # Fallback: cluster by x_mid with a wider tolerance when boxes overlap heavily
    mids = sorted(float(it["x_mid"]) for it in col_boxes)
    col_tol = max(35.0, median_h * 2.4)
    clusters: list[list[float]] = []
    for xm in mids:
        if not clusters or (xm - clusters[-1][-1]) > col_tol:
            clusters.append([xm])
        else:
            clusters[-1].append(xm)
    return [(min(c), max(c)) for c in clusters]


def ocr_boxes_to_markdown(
    detections: list[tuple[list[list[float]], str, float]],
    prefer_markdown_table: bool = True,
) -> tuple[str, bool]:
    """Convert raw OCR bounding boxes [(quad, text, score), ...] to Markdown or GFM Markdown table.

    Groups text boxes into horizontal rows by vertical center, infers column bands using horizontal
    interval projection (handling both left-aligned and centered table cells), and preserves
    top-to-bottom reading order inside multi-line cells.
    """
    if not detections:
        return ("", False)

    items: list[dict[str, float | str]] = []
    heights: list[float] = []
    for box, text, _score in detections:
        cleaned = " ".join(str(text).split())
        if not cleaned:
            continue
        xs = [float(pt[0]) for pt in box]
        ys = [float(pt[1]) for pt in box]
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        h = max(1.0, y_max - y_min)
        heights.append(h)
        items.append(
            {
                "x_min": x_min,
                "x_max": x_max,
                "x_mid": (x_min + x_max) / 2.0,
                "y_mid": (y_min + y_max) / 2.0,
                "height": h,
                "text": cleaned,
            }
        )

    if not items:
        return ("", False)

    median_h = sorted(heights)[len(heights) // 2]
    row_tolerance = max(8.0, median_h * 0.65)

    # Sort top-to-bottom, cluster into horizontal rows
    items.sort(key=lambda it: (float(it["y_mid"]), float(it["x_min"])))
    rows: list[list[dict[str, float | str]]] = []
    for item in items:
        if not rows:
            rows.append([item])
            continue
        row_y = sum(float(x["y_mid"]) for x in rows[-1]) / len(rows[-1])
        if abs(float(item["y_mid"]) - row_y) <= row_tolerance:
            rows[-1].append(item)
        else:
            rows.append([item])

    for row in rows:
        row.sort(key=lambda it: float(it["x_min"]))

    multi_col_rows = sum(1 for r in rows if len(r) >= 2)
    is_table_like = prefer_markdown_table and len(rows) >= 2 and multi_col_rows >= max(2, len(rows) // 2)

    if not is_table_like:
        text_lines = [" ".join(str(it["text"]) for it in row) for row in rows]
        return (postprocess_ocr_markdown("\n".join(text_lines)), False)

    bands = _infer_column_bands(rows, median_h)
    num_cols = max(2, len(bands))
    band_centers = [((b[0] + b[1]) / 2.0) for b in bands]

    def _assign_col(it: dict[str, float | str]) -> int:
        x0, x1, xm = float(it["x_min"]), float(it["x_max"]), float(it["x_mid"])
        best_c = -1
        best_overlap = 0.0
        for idx, (b0, b1) in enumerate(bands):
            ov = min(x1, b1) - max(x0, b0)
            if ov > best_overlap:
                best_overlap = ov
                best_c = idx
        if best_c >= 0:
            return best_c
        return min(range(len(band_centers)), key=lambda idx: abs(band_centers[idx] - xm))

    y_line_quantum = max(4.0, median_h * 0.35)
    table_rows: list[list[str]] = []
    for row in rows:
        cell_buckets: list[list[dict[str, float | str]]] = [[] for _ in range(num_cols)]
        for item in row:
            c_idx = _assign_col(item)
            cell_buckets[c_idx].append(item)
        cells: list[str] = []
        for bucket in cell_buckets:
            if not bucket:
                cells.append("")
                continue
            # Preserve vertical top-to-bottom reading order inside multi-line cells
            bucket.sort(key=lambda it: (round(float(it["y_mid"]) / y_line_quantum), float(it["x_min"])))
            cells.append(_escape_md_cell(" ".join(str(it["text"]) for it in bucket)))
        table_rows.append(cells)

    # Drop completely empty columns
    non_empty_cols = [c for c in range(num_cols) if any(r[c].strip() for r in table_rows)]
    if not non_empty_cols:
        return ("", False)
    trimmed = [[r[c] for c in non_empty_cols] for r in table_rows]

    header = trimmed[0]
    body = trimmed[1:]
    md_lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * len(header)) + " |",
    ]
    for r in body:
        md_lines.append("| " + " | ".join(r) + " |")
    return (postprocess_ocr_markdown("\n".join(md_lines)), True)


_RAPIDOCR_LANG_MAP = {
    "ja": "japan",
    "jp": "japan",
    "japan": "japan",
    "ko": "korean",
    "korean": "korean",
    "ar": "arabic",
    "arabic": "arabic",
    "ru": "cyrillic",
    "cyrillic": "cyrillic",
    "hi": "devanagari",
    "devanagari": "devanagari",
    "latin": "latin",
    "fr": "latin",
    "de": "latin",
    "es": "latin",
    "it": "latin",
    "pt": "latin",
    "vi": "latin",
    "th": "th",
    "el": "el",
    "cht": "chinese_cht",
    "chinese_cht": "chinese_cht",
}


class PaddleOCRService:
    """Lazy-loading OCR wrapper supporting fast RapidOCR (ONNX Runtime, default), server-model retry, and PaddleOCR."""

    def __init__(self, config: OCRConfig | None = None) -> None:
        self.config = config or OCRConfig()
        self._engine: Any = None
        self._engine_kind: str | None = None
        self._server_engine: Any = None
        self._server_engine_failed: bool = False
        self._paddle_fallback_engine: Any = None
        self._paddle_fallback_kind: str | None = None
        self._paddle_fallback_failed: bool = False

    def _init_rapidocr_server(self) -> Any | None:
        """Lazily initialize higher-accuracy RapidOCR SERVER models for quality-triggered retries."""
        if self._server_engine is not None:
            return self._server_engine
        if self._server_engine_failed:
            return None

        use_gpu = self.config.device == "cuda"
        lang_key = (self.config.lang or "en").strip().lower()
        rapid_lang = _RAPIDOCR_LANG_MAP.get(lang_key)
        try:
            from rapidocr import ModelType, RapidOCR  # type: ignore[import-not-found]

            params: dict[str, Any] = {
                "Global.log_level": "warning",
                "Global.use_cls": True,
                "Det.model_type": ModelType.SERVER,
                "Rec.model_type": ModelType.SERVER,
                "EngineConfig.onnxruntime.use_cuda": use_gpu,
            }
            if rapid_lang:
                params["Rec.lang_type"] = rapid_lang

            try:
                self._server_engine = RapidOCR(params=params)
            except Exception as exc:
                if use_gpu:
                    params["EngineConfig.onnxruntime.use_cuda"] = False
                    self._server_engine = RapidOCR(params=params)
                else:
                    raise exc
            logger.info("Initialized RapidOCR SERVER retry engine (device=%s)", "cuda" if use_gpu else "cpu")
            return self._server_engine
        except Exception as exc:
            logger.warning("RapidOCR SERVER retry model unavailable (%s).", exc)
            self._server_engine_failed = True
            return None

    @staticmethod
    def _extract_rapidocr_detections(res: Any) -> list[tuple[list[list[float]], str, float]]:
        detections: list[tuple[list[list[float]], str, float]] = []
        boxes = getattr(res, "boxes", None)
        txts = getattr(res, "txts", None) or ()
        scores = getattr(res, "scores", None)
        if boxes is not None and len(txts) > 0:
            score_list = list(scores) if scores is not None else [1.0] * len(txts)
            for poly, text, score in zip(boxes, txts, score_list):
                box = [[float(pt[0]), float(pt[1])] for pt in poly]
                detections.append((box, str(text), float(score)))
        return detections

    @staticmethod
    def _save_enhanced_image(source_path: Path, dst_path: Path) -> None:
        """Create an OCR-enhanced image (white border padding, upscale if small, autocontrast & sharpen)."""
        with Image.open(source_path) as img:
            rgb = img.convert("RGB")
            w, h = rgb.size
            if min(w, h) < 1200:
                scale = min(2.0, 1400.0 / max(1, min(w, h)))
                if scale > 1.15:
                    rgb = rgb.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
            rgb = ImageOps.expand(rgb, border=24, fill=(255, 255, 255))
            rgb = ImageOps.autocontrast(rgb, cutoff=1)
            rgb = ImageEnhance.Sharpness(rgb).enhance(1.35)
            rgb.save(dst_path, format="PNG")

    def _init_rapidocr(self) -> bool:
        """Initialize RapidOCR (ONNX Runtime PP-OCR models) for fast CPU/CUDA inference."""
        use_gpu = self.config.device == "cuda"
        lang_key = (self.config.lang or "en").strip().lower()
        rapid_lang = _RAPIDOCR_LANG_MAP.get(lang_key)

        try:
            from rapidocr import RapidOCR  # type: ignore[import-not-found]

            params: dict[str, Any] = {
                "Global.log_level": "warning",
                "Global.use_cls": True,
                "EngineConfig.onnxruntime.use_cuda": use_gpu,
            }
            if rapid_lang:
                params["Rec.lang_type"] = rapid_lang

            try:
                self._engine = RapidOCR(params=params)
            except Exception as exc:
                if use_gpu:
                    logger.warning("RapidOCR CUDA init failed (%s); falling back to CPU ONNX Runtime.", exc)
                    params["EngineConfig.onnxruntime.use_cuda"] = False
                    self._engine = RapidOCR(params=params)
                else:
                    raise
            self._engine_kind = "rapidocr"
            logger.info("Initialized RapidOCR (ONNX Runtime) on %s", "cuda" if use_gpu else "cpu")
            return True
        except ImportError:
            pass

        # Fallback for legacy `rapidocr-onnxruntime` package
        try:
            from rapidocr_onnxruntime import RapidOCR as LegacyRapidOCR  # type: ignore[import-not-found]

            self._engine = LegacyRapidOCR()
            self._engine_kind = "rapidocr_legacy"
            logger.info("Initialized legacy rapidocr-onnxruntime")
            return True
        except ImportError:
            return False

    def _init_paddleocr(self) -> bool:
        """Initialize PaddleOCR (PP-StructureV3 / PPStructure / PaddleOCR)."""
        use_gpu = self.config.device == "cuda"
        device_str = "gpu" if use_gpu else "cpu"

        # Workaround for PaddlePaddle 3.3.x + PaddleX PIR/oneDNN CPU bug:
        # `ConvertPirAttribute2RuntimeAttribute not support [pir::ArrayAttribute<pir::DoubleAttribute>]`
        if not use_gpu:
            os.environ.setdefault("PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT", "0")
            os.environ.setdefault("FLAGS_use_mkldnn", "0")

        try:
            import paddleocr  # type: ignore[import-not-found]
        except ImportError:
            return False

        # 1) Try PP-StructureV3 (PaddleOCR 3.x) — best for tables -> Markdown
        if self.config.use_structure_v3 and hasattr(paddleocr, "PPStructureV3"):
            try:
                v3_kwargs: dict[str, Any] = {
                    "use_doc_orientation_classify": False,
                    "use_doc_unwarping": False,
                    "use_textline_orientation": False,
                    "use_table_recognition": True,
                    "device": device_str,
                }
                if not use_gpu:
                    v3_kwargs["enable_mkldnn"] = False
                try:
                    self._engine = paddleocr.PPStructureV3(**v3_kwargs)
                except TypeError:
                    v3_kwargs.pop("enable_mkldnn", None)
                    self._engine = paddleocr.PPStructureV3(**v3_kwargs)
                self._engine_kind = "pp_structure_v3"
                logger.info("Initialized PaddleOCR PPStructureV3 on %s", device_str)
                return True
            except Exception as exc:  # pragma: no cover - runtime env dependent
                logger.warning("PPStructureV3 init failed (%s); falling back to PaddleOCR.", exc)

        # 2) Try legacy PPStructure (PaddleOCR 2.x)
        if self.config.use_structure_v3 and hasattr(paddleocr, "PPStructure"):
            try:
                self._engine = paddleocr.PPStructure(
                    table=True,
                    ocr=True,
                    show_log=False,
                    lang=self.config.lang,
                    use_gpu=use_gpu,
                    enable_mkldnn=False,
                )
                self._engine_kind = "pp_structure_v2"
                logger.info("Initialized PaddleOCR PPStructure (v2) on %s", device_str)
                return True
            except Exception as exc:  # pragma: no cover
                logger.warning("PPStructure v2 init failed (%s); falling back to PaddleOCR.", exc)

        # 3) Standard PaddleOCR (works in both 2.x and 3.x)
        try:
            ocr_kwargs: dict[str, Any] = {
                "lang": self.config.lang,
                "device": device_str,
            }
            if not use_gpu:
                ocr_kwargs["enable_mkldnn"] = False
            self._engine = paddleocr.PaddleOCR(**ocr_kwargs)
            self._engine_kind = "paddleocr_v3"
        except TypeError:
            self._engine = paddleocr.PaddleOCR(
                use_angle_cls=True,
                lang=self.config.lang,
                use_gpu=use_gpu,
                enable_mkldnn=False,
                show_log=False,
            )
            self._engine_kind = "paddleocr_v2"
        logger.info("Initialized %s on %s", self._engine_kind, device_str)
        return True

    def _init_engine(self) -> None:
        if self._engine is not None:
            return

        pref = (self.config.engine or "rapidocr").strip().lower()
        if pref == "rapidocr":
            if self._init_rapidocr():
                return
            raise RuntimeError(
                "RapidOCR is not installed. Install fast CPU OCR with:\n"
                "  pip install rapidocr onnxruntime\n"
                "Or switch `ocr.engine = 'paddleocr'` in doc_rag.toml."
            )

        if pref == "paddleocr":
            if self._init_paddleocr():
                return
            raise RuntimeError(
                "PaddleOCR is not installed. Install it with:\n"
                "  CPU:  pip install paddlepaddle paddleocr\n"
                "  CUDA: install paddlepaddle-gpu matching your CUDA version, then `pip install paddleocr`\n"
                "Or switch `ocr.engine = 'rapidocr'` for fast CPU ONNX OCR."
            )

        # `auto`: prefer fast RapidOCR (ONNX Runtime), fall back to PaddleOCR
        if self._init_rapidocr() or self._init_paddleocr():
            return
        raise RuntimeError(
            "No OCR engine is installed. Install fast CPU OCR (recommended) with:\n"
            "  pip install rapidocr onnxruntime\n"
            "Or install PaddleOCR with:\n"
            "  pip install paddlepaddle paddleocr"
        )

    def parse_image_to_markdown(
        self,
        image_path: str | Path,
        prefer_markdown_table: bool = True,
    ) -> dict[str, Any]:
        """Parse an image with RapidOCR or PaddleOCR and return structured Markdown (with GFM tables)."""
        path = Path(image_path).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Image file not found: {path}")

        self._init_engine()
        assert self._engine is not None

        if self._engine_kind == "rapidocr":
            try:
                with Image.open(path) as _im:
                    img_size: tuple[int, int] | None = _im.size
            except Exception:
                img_size = None

            res = self._engine(str(path))
            detections = self._extract_rapidocr_detections(res)
            md, has_table = ocr_boxes_to_markdown(
                detections,
                prefer_markdown_table=prefer_markdown_table,
            )
            best_quality = assess_ocr_quality(
                detections,
                md,
                image_size=img_size,
                min_confidence=self.config.min_confidence,
            )
            best_md = md
            best_has_table = has_table
            best_engine = self._engine_kind
            retried = False
            retry_strategy = ""

            if (
                self.config.enable_quality_retry
                and best_quality["needs_retry"]
                and self.config.retry_engine != "none"
            ):
                logger.info(
                    "OCR quality below threshold on %s (score=%.3f, conf=%.3f, issues=%s); retrying with stronger model/preprocessing.",
                    path.name,
                    best_quality["score"],
                    best_quality["mean_confidence"],
                    best_quality["issues"],
                )
                retried = True

                # Retry 1: RapidOCR SERVER det+rec models on original image
                if self.config.retry_engine in ("rapidocr_server", "auto"):
                    srv = self._init_rapidocr_server()
                    if srv is not None:
                        try:
                            srv_res = srv(str(path))
                            srv_dets = self._extract_rapidocr_detections(srv_res)
                            srv_md, srv_tbl = ocr_boxes_to_markdown(
                                srv_dets,
                                prefer_markdown_table=prefer_markdown_table,
                            )
                            srv_q = assess_ocr_quality(
                                srv_dets,
                                srv_md,
                                image_size=img_size,
                                min_confidence=self.config.min_confidence,
                            )
                            if srv_q["score"] > best_quality["score"] or (
                                srv_q["char_count"] > best_quality["char_count"] * 1.25
                                and srv_q["mean_confidence"] >= best_quality["mean_confidence"] - 0.03
                            ):
                                best_quality = srv_q
                                best_md = srv_md
                                best_has_table = srv_tbl
                                best_engine = "rapidocr_server"
                                retry_strategy = "rapidocr_server"
                        except Exception as exc:
                            logger.warning("RapidOCR SERVER retry failed on %s: %s", path.name, exc)

                # Retry 2: Enhanced image preprocessing (border + upscale + autocontrast + sharpen)
                if best_quality["needs_retry"]:
                    active_retry_eng = self._server_engine or self._engine
                    eng_label = "rapidocr_server_enhanced" if self._server_engine is not None else "rapidocr_enhanced"
                    try:
                        with tempfile.TemporaryDirectory(prefix="doc_rag_ocr_") as tmp_dir:
                            enh_path = Path(tmp_dir) / "enhanced.png"
                            self._save_enhanced_image(path, enh_path)
                            enh_res = active_retry_eng(str(enh_path))
                            enh_dets = self._extract_rapidocr_detections(enh_res)
                            enh_md, enh_tbl = ocr_boxes_to_markdown(
                                enh_dets,
                                prefer_markdown_table=prefer_markdown_table,
                            )
                            enh_q = assess_ocr_quality(
                                enh_dets,
                                enh_md,
                                image_size=img_size,
                                min_confidence=self.config.min_confidence,
                            )
                            if enh_q["score"] > best_quality["score"]:
                                best_quality = enh_q
                                best_md = enh_md
                                best_has_table = enh_tbl
                                best_engine = eng_label
                                retry_strategy = eng_label
                    except Exception as exc:
                        logger.warning("Enhanced preprocessing OCR retry failed on %s: %s", path.name, exc)

                # Retry 3: Escalate to PaddleOCR / PPStructureV3 if installed and requested
                if (
                    best_quality["needs_retry"]
                    and self.config.retry_engine in ("paddleocr", "auto")
                    and not self._paddle_fallback_failed
                ):
                    try:
                        if self._paddle_fallback_engine is None:
                            paddle_svc = PaddleOCRService(
                                self.config.model_copy(
                                    update={"engine": "paddleocr", "enable_quality_retry": False}
                                )
                            )
                            if paddle_svc._init_paddleocr():
                                self._paddle_fallback_engine = paddle_svc
                                self._paddle_fallback_kind = paddle_svc._engine_kind
                            else:
                                self._paddle_fallback_failed = True
                        if self._paddle_fallback_engine is not None:
                            p_res = self._paddle_fallback_engine.parse_image_to_markdown(
                                path,
                                prefer_markdown_table=prefer_markdown_table,
                            )
                            p_md = postprocess_ocr_markdown(str(p_res.get("markdown", "")))
                            if len(p_md) > max(len(best_md), 16):
                                best_md = p_md
                                best_has_table = bool(p_res.get("has_table", "| --- |" in p_md))
                                best_engine = str(p_res.get("engine", "paddleocr"))
                                retry_strategy = f"paddleocr({best_engine})"
                    except Exception as exc:
                        logger.warning("PaddleOCR escalation failed on %s: %s", path.name, exc)
                        self._paddle_fallback_failed = True

            return {
                "image_path": str(path),
                "engine": best_engine,
                "has_table": best_has_table,
                "markdown": best_md,
                "mean_confidence": best_quality["mean_confidence"],
                "quality_score": best_quality["score"],
                "retried": retried,
                "retry_strategy": retry_strategy,
            }

        if self._engine_kind == "rapidocr_legacy":
            raw_res, _elapse = self._engine(str(path))
            detections = []
            for item in raw_res or []:
                if not item or len(item) < 2:
                    continue
                box = [[float(pt[0]), float(pt[1])] for pt in item[0]]
                txt = str(item[1])
                score = float(item[2]) if len(item) > 2 else 1.0
                detections.append((box, txt, score))
            md, has_table = ocr_boxes_to_markdown(
                detections,
                prefer_markdown_table=prefer_markdown_table,
            )
            return {
                "image_path": str(path),
                "engine": self._engine_kind,
                "has_table": has_table,
                "markdown": md,
            }

        if self._engine_kind == "pp_structure_v3":
            output = self._engine.predict(input=str(path))
            md_parts: list[str] = []
            for res in output:
                md_info = getattr(res, "markdown", None)
                if isinstance(md_info, dict) and md_info.get("markdown_texts"):
                    md_parts.append(str(md_info["markdown_texts"]))
                elif isinstance(md_info, str):
                    md_parts.append(md_info)
            raw_md = "\n\n".join(p for p in md_parts if p.strip())
            clean_md = convert_html_tables_in_markdown(raw_md)
            return {
                "image_path": str(path),
                "engine": self._engine_kind,
                "has_table": ("| --- |" in clean_md),
                "markdown": clean_md,
            }

        if self._engine_kind == "pp_structure_v2":
            results = self._engine(str(path))
            blocks: list[str] = []
            has_table = False
            for item in results or []:
                item_type = item.get("type", "")
                res_data = item.get("res")
                if item_type == "table" and isinstance(res_data, dict) and res_data.get("html"):
                    blocks.append(html_table_to_markdown(str(res_data["html"])))
                    has_table = True
                elif isinstance(res_data, list):
                    lines = [str(entry.get("text", "")).strip() for entry in res_data if isinstance(entry, dict)]
                    text = "\n".join(line for line in lines if line)
                    if text:
                        blocks.append(text)
            return {
                "image_path": str(path),
                "engine": self._engine_kind,
                "has_table": has_table,
                "markdown": "\n\n".join(blocks).strip(),
            }

        # Standard PaddleOCR v3 (`predict`) or v2 (`ocr`)
        detections: list[tuple[list[list[float]], str, float]] = []
        if self._engine_kind == "paddleocr_v3" and hasattr(self._engine, "predict"):
            pred = self._engine.predict(str(path))
            for page in pred or []:
                polys = page.get("dt_polys") or page.get("rec_polys") or []
                texts = page.get("rec_texts") or []
                scores = page.get("rec_scores") or [1.0] * len(texts)
                for poly, text, score in zip(polys, texts, scores):
                    box = [[float(pt[0]), float(pt[1])] for pt in poly]
                    detections.append((box, str(text), float(score)))
        else:
            raw = self._engine.ocr(str(path), cls=True)
            for page in raw or []:
                if not page:
                    continue
                for line in page:
                    if not line or len(line) < 2:
                        continue
                    box = line[0]
                    txt, score = line[1]
                    detections.append((box, str(txt), float(score)))

        md, has_table = ocr_boxes_to_markdown(detections, prefer_markdown_table=prefer_markdown_table)
        return {
            "image_path": str(path),
            "engine": self._engine_kind or "paddleocr",
            "has_table": has_table,
            "markdown": md,
        }
