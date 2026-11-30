"""PaddleOCR image parser converting images & tables into clean GitHub-Flavored Markdown tables."""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup

from doc_rag.config import OCRConfig

logger = logging.getLogger(__name__)

_HTML_TABLE_RE = re.compile(r"<table\b[^>]*>.*?</table>", re.IGNORECASE | re.DOTALL)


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


def ocr_boxes_to_markdown(
    detections: list[tuple[list[list[float]], str, float]],
    prefer_markdown_table: bool = True,
) -> tuple[str, bool]:
    """Convert raw PaddleOCR bounding boxes [(quad, text, score), ...] to Markdown or Markdown table.

    Groups text boxes into horizontal rows by vertical center, then checks if rows form
    a multi-column layout. If so (and `prefer_markdown_table=True`), outputs a GFM table.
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

    # Sort top-to-bottom, cluster into rows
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
        return ("\n".join(text_lines).strip(), False)

    # Infer column anchors from x_min clusters
    all_x = sorted(float(it["x_min"]) for row in rows for it in row)
    col_anchors: list[float] = []
    col_tol = max(25.0, median_h * 1.8)
    for x in all_x:
        if not col_anchors or (x - col_anchors[-1]) > col_tol:
            col_anchors.append(x)

    num_cols = max(2, len(col_anchors))
    table_rows: list[list[str]] = []
    for row in rows:
        cells = [""] * num_cols
        for item in row:
            x = float(item["x_min"])
            best_c = min(range(num_cols), key=lambda idx: abs(col_anchors[idx] - x))
            if cells[best_c]:
                cells[best_c] = f"{cells[best_c]} {item['text']}"
            else:
                cells[best_c] = str(item["text"])
        table_rows.append([_escape_md_cell(c) for c in cells])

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
    return ("\n".join(md_lines), True)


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
    """Lazy-loading OCR wrapper supporting fast RapidOCR (ONNX Runtime, default) and PaddleOCR."""

    def __init__(self, config: OCRConfig | None = None) -> None:
        self.config = config or OCRConfig()
        self._engine: Any = None
        self._engine_kind: str | None = None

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
            res = self._engine(str(path))
            detections: list[tuple[list[list[float]], str, float]] = []
            boxes = getattr(res, "boxes", None)
            txts = getattr(res, "txts", None) or ()
            scores = getattr(res, "scores", None)
            if boxes is not None and len(txts) > 0:
                score_list = list(scores) if scores is not None else [1.0] * len(txts)
                for poly, text, score in zip(boxes, txts, score_list):
                    box = [[float(pt[0]), float(pt[1])] for pt in poly]
                    detections.append((box, str(text), float(score)))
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
