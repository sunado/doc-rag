"""Stage-2 Knowledge Graph Linker (`doc-rag link`) powered by GLiNER2/GLiNER2.5 (or LLM/heuristic).

Separates fast ingestion (`doc-rag index`) from high-precision semantic entity & relation linking
(`doc-rag link`). Reads existing chunks from SQLite without re-converting files, re-running OCR,
or re-embedding chunks, then atomically replaces each document's KG entities & relations.
"""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

from doc_rag.config import AppConfig, LinkingConfig
from doc_rag.kg.extractor import (
    KnowledgeGraphExtractor,
    _clean_phrase,
    _is_noise_entity,
    _normalize_relation_type,
    extract_kg_heuristic,
)
from doc_rag.kg.languages import MergedLanguageRules, resolve_language_rules_for_text
from doc_rag.kg.store import KnowledgeGraphStore
from doc_rag.llm.client import EmbeddingClient, LLMClient
from doc_rag.models import (
    ChunkRecord,
    EntityItem,
    KGExtractionResult,
    LinkSummary,
    RelationItem,
    SourcePosition,
)

logger = logging.getLogger(__name__)

_FILENAME_HEADING_RE = re.compile(
    r"^#{1,6}\s+.*\.(?:pdf|docx?|xlsx?|pptx?|txt|md|csv|html?|xml|json)\s*$",
    re.IGNORECASE,
)
_OCR_BOILERPLATE_LINE_RE = re.compile(
    r"^(?:#{1,6}\s*OCR Content\b|Here is the cleaned Markdown\b|<!--\s*doc_rag:loc\b)",
    re.IGNORECASE,
)
_CJK_ONLY_TOK_RE = re.compile(r"^[\u3040-\u30ff\u4e00-\u9fff\u3005\u30fc]+$")
_PAREN_ABBR_SUFFIX_RE = re.compile(r"\s*[（(]\s*[A-Z][A-Za-z0-9\-/]{1,11}\s*[）)]\s*$")
_OCR_SYMBOL_NOISE_RE = re.compile(r"[□☐■●○△▲※▶▽|—]")
_NUMERIC_OR_MEASURE_RE = re.compile(
    r"^[\d０-９,.\-～〜~/%％\s]+(?:位|人|人泊|件|回|日|日間|日間以上|月|年|円|万円|億円|万|億|社|個|km\s*2?|㎡)?$"
)
_FOOTNOTE_JUNK_RE = re.compile(
    r"(?:出典|に基づき|が作成|ocr\s*content|here\s+is\s+the\s+cleaned|\d+\s+jnto\b)",
    re.IGNORECASE,
)
_SURVEY_CODE_ABBR_RE = re.compile(r"^[A-Z]\d{1,2}$")
_GENERIC_EN_ABBR_EXPANSIONS = frozenset(
    {
        "computing",
        "materials",
        "engineering",
        "devices",
        "research",
        "system",
        "systems",
        "data",
        "report",
        "table",
        "summary",
        "analysis",
        "overview",
        "index",
        "total",
        "other",
    }
)
_EN_ORG_SUFFIX_RE = re.compile(
    r"\b(?:Organization|Organisation|Agency|Fund|Bank|Institute|Ministry|Bureau|"
    r"Association|Committee|University|Council|Authority|Commission|Federation|"
    r"Board|Corporation|Company|Center|Centre|Foundation|Office|Department)\b$",
    re.IGNORECASE,
)
_JP_ADMIN_LOC_RE = re.compile(r"^[\u4e00-\u9fff\u30a0-\u30ff\u30fc]{2,12}[都道府県市区町村州省]$")
_JP_FOOTNOTE_ATTRIBUTION_RE = re.compile(r"([^。\n]{2,60})に基づき([^。\n]{2,60})が作成")

_LINKER_PIPELINE_VERSION = "v2"

# Domain/range semantic type constraints for GLiNER2 relation extraction
_RELATION_ALLOWED_TYPES: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "FOUNDER_OF": (
        frozenset({"PERSON"}),
        frozenset({"ORG", "PRODUCT", "CONCEPT"}),
    ),
    "LOCATED_IN": (
        frozenset({"LOCATION", "ORG"}),
        frozenset({"LOCATION"}),
    ),
    "PUBLISHED_BY": (
        frozenset({"PRODUCT", "CONCEPT", "TECH", "METRIC"}),
        frozenset({"ORG", "PERSON"}),
    ),
    "CREATED_BY": (
        frozenset({"PRODUCT", "CONCEPT", "TECH", "METRIC"}),
        frozenset({"ORG", "PERSON"}),
    ),
    "MANAGES": (
        frozenset({"ORG", "PERSON", "TECH", "PRODUCT"}),
        frozenset({"ORG", "PRODUCT", "TECH", "CONCEPT", "METRIC", "LOCATION"}),
    ),
    "MEASURES": (
        frozenset({"ORG", "PRODUCT", "TECH", "CONCEPT"}),
        frozenset({"METRIC", "CONCEPT", "PRODUCT"}),
    ),
    "USES": (
        frozenset({"ORG", "PERSON", "PRODUCT", "TECH", "CONCEPT"}),
        frozenset({"PRODUCT", "TECH", "CONCEPT", "METRIC", "ORG"}),
    ),
    "PART_OF": (
        frozenset({"LOCATION", "ORG", "PRODUCT", "TECH", "CONCEPT", "METRIC"}),
        frozenset({"LOCATION", "ORG", "PRODUCT", "TECH", "CONCEPT"}),
    ),
    "APPLIES_TO": (
        frozenset({"PRODUCT", "TECH", "CONCEPT", "METRIC", "ORG"}),
        frozenset({"ORG", "PERSON", "PRODUCT", "TECH", "CONCEPT", "METRIC", "LOCATION"}),
    ),
}


def _collapse_spaced_cjk(text: str) -> str:
    """Merge vertical-PDF single-character CJK spacing (e.g. `日 本` -> `日本`, `フ ラ ン ス` -> `フランス`)."""
    tokens = text.split()
    if len(tokens) <= 1:
        return text
    merged: list[str] = [tokens[0]]
    for tok in tokens[1:]:
        prev = merged[-1]
        if (
            _CJK_ONLY_TOK_RE.match(prev)
            and _CJK_ONLY_TOK_RE.match(tok)
            and (len(prev) == 1 or len(tok) == 1)
        ):
            merged[-1] = prev + tok
        else:
            merged.append(tok)
    return " ".join(merged)


def _has_unbalanced_brackets(text: str) -> bool:
    for open_ch, close_ch in (("(", ")"), ("（", "）"), ("「", "」"), ("【", "】"), ("[", "]")):
        if text.count(open_ch) != text.count(close_ch):
            return True
    return False


def _infer_entity_type_override(
    name: str,
    current_type: str,
    rules: MergedLanguageRules,
) -> str:
    """Fix common multilingual typing errors (e.g. Japanese prefectures typed as ORG/PERSON, orgs typed as CONCEPT)."""
    # Japanese/English organization patterns upgrade CONCEPT/TECH -> ORG
    if current_type in {"CONCEPT", "TECH"}:
        if _EN_ORG_SUFFIX_RE.search(name) or any(p.search(name) for p in rules.org_patterns):
            return "ORG"
    # Japanese administrative divisions (`〜県`, `〜市`, `〜州`, `〜省`) should be LOCATION unless org-suffixed
    if current_type in {"ORG", "PERSON", "CONCEPT"} and _JP_ADMIN_LOC_RE.match(name):
        if not any(p.search(name) for p in rules.org_patterns):
            return "LOCATION"
    return current_type


def _is_relation_type_compatible(rel_type: str, src_type: str, tgt_type: str) -> bool:
    """Check domain/range entity type compatibility for a semantic relation."""
    if rel_type == "ABBREVIATION_OF":
        return True
    bounds = _RELATION_ALLOWED_TYPES.get(rel_type)
    if bounds is not None:
        allowed_src, allowed_tgt = bounds
        if src_type not in allowed_src or tgt_type not in allowed_tgt:
            return False
    if rel_type == "PART_OF":
        # Avoid statistical/tech codes (`VFN`, `TCEN`) or orgs being marked PART_OF a LOCATION,
        # and require LOCATION PART_OF to target another LOCATION
        if tgt_type == "LOCATION" and src_type != "LOCATION":
            return False
        if src_type == "LOCATION" and tgt_type != "LOCATION":
            return False
    return True


def _is_footnote_compilation_false_relation(
    rel_type: str,
    src_name: str,
    tgt_name: str,
    source_text: str,
) -> bool:
    """Block false CREATED_BY/FOUNDER_OF extracted from Japanese chart compilation footnotes (`Xに基づきYが作成`)."""
    if rel_type not in {"CREATED_BY", "FOUNDER_OF"} or "に基づき" not in source_text:
        return False
    for m in _JP_FOOTNOTE_ATTRIBUTION_RE.finditer(source_text):
        clause = m.group(0)
        if src_name in clause and tgt_name in clause:
            return True
    return False


class CJKTokenSplitter:
    """Multilingual word splitter for GLiNER2 supporting English, Japanese (Kanji/Kana), and CJK.

    Default whitespace splitting fuses unspaced Japanese sentences into one token; splitting
    Katakana runs and individual Kanji/Hiragana characters allows GLiNER2.5's boundary predictor
    to locate exact Japanese entity and relation spans cleanly without MeCab.
    """

    _PATTERN = re.compile(
        r"[A-Za-z0-9]+(?:[-_./][A-Za-z0-9]+)*"
        r"|[\u30a0-\u30ff\u30fc]+"
        r"|[\u4e00-\u9fff\u3005]"
        r"|[\u3040-\u309f]"
        r"|[^\s]"
    )

    def __call__(self, text: str, lower: bool = True) -> Iterator[tuple[str, int, int]]:
        for m in self._PATTERN.finditer(text):
            tok = m.group()
            yield (tok.lower() if lower else tok), m.start(), m.end()


def _strip_unbalanced_paren_tail(text: str) -> str:
    """Truncate dangling unclosed parenthetical tails (e.g. `日本政府観光局（JNTO` -> `日本政府観光局`)."""
    out = text
    for open_ch, close_ch in (("(", ")"), ("（", "）"), ("「", "」"), ("【", "】"), ("[", "]")):
        if open_ch in out and out.count(open_ch) > out.count(close_ch):
            idx = out.rfind(open_ch)
            prefix = out[:idx].strip()
            if len(prefix) >= 2:
                out = prefix
    return out


def _prepare_chunk_text_for_gliner(text: str, max_chars: int = 1000) -> str:
    """Clean raw Markdown table pipes and filename headings so GLiNER2 sees clean prose/clauses."""
    windows = _prepare_gliner_windows(text, window_chars=max_chars, overlap_chars=0, max_windows=1)
    return windows[0][0] if windows else ""


def _prepare_gliner_windows(
    text: str,
    *,
    window_chars: int = 950,
    overlap_chars: int = 120,
    max_windows: int = 3,
) -> list[tuple[str, bool]]:
    """Split a chunk into line-aligned cleaned windows `(window_text, is_table_heavy)`.

    Covers full 2000-char chunks without silent truncation, strips OCR/filename boilerplate,
    and flags dense Markdown table windows so relation extraction can be skipped on table rows
    while still extracting entities.
    """
    cleaned_lines: list[tuple[str, bool]] = []
    for raw_ln in text.splitlines():
        s = raw_ln.strip()
        if not s:
            continue
        if _FILENAME_HEADING_RE.match(s) or _OCR_BOILERPLATE_LINE_RE.match(s):
            continue
        # Handle Markdown table lines separately from prose
        if s.startswith("|") and s.endswith("|") and s.count("|") >= 2:
            cells = [c.strip() for c in s.strip("|").split("|")]
            if all(set(c) <= {"-", ":", " "} for c in cells):
                continue
            non_empty = [c for c in cells if c]
            if non_empty:
                # Join with newline/space rather than fake `—` clauses; mark as table line
                cleaned_lines.append(("  ".join(non_empty), True))
            continue
        if s.startswith("#"):
            s = s.lstrip("#").strip()
            # Skip bare page/slide/sheet headings like `Page 12`, `Slide 4`
            if re.fullmatch(r"(?:Page|Slide|Sheet)\s+['\"]?[^'\"]+['\"]?", s, re.IGNORECASE):
                continue
        if s:
            cleaned_lines.append((s, False))

    if not cleaned_lines:
        return []

    windows: list[tuple[str, bool]] = []
    n = len(cleaned_lines)
    idx = 0
    while idx < n and len(windows) < max_windows:
        start_idx = idx
        buf: list[str] = []
        buf_len = 0
        table_cnt = 0
        prose_cnt = 0
        while idx < n:
            ln, is_tbl = cleaned_lines[idx]
            add_len = len(ln) + (1 if buf else 0)
            if buf and buf_len + add_len > window_chars:
                break
            # Truncate single ultra-wide Excel row to window_chars
            if not buf and len(ln) > window_chars:
                ln = ln[:window_chars]
            buf.append(ln)
            buf_len += len(ln) + (1 if len(buf) > 1 else 0)
            if is_tbl:
                table_cnt += 1
            else:
                prose_cnt += 1
            idx += 1

        win_text = "\n".join(buf).strip()
        total_ln = table_cnt + prose_cnt
        is_table_heavy = total_ln > 0 and (table_cnt / total_ln) >= 0.45
        if len(win_text) >= 8:
            windows.append((win_text, is_table_heavy))

        if idx >= n or overlap_chars <= 0:
            break
        back_idx = idx
        ov = 0
        while back_idx > start_idx + 1 and ov < overlap_chars:
            back_idx -= 1
            ov += len(cleaned_lines[back_idx][0]) + 1
        idx = back_idx

    return windows


def _merge_raw_gliner_outputs(outputs: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge GLiNER2 raw dicts from multiple windows of the same chunk."""
    if not outputs:
        return {}
    if len(outputs) == 1:
        return outputs[0] if isinstance(outputs[0], dict) else {}

    merged_ents: dict[str, list[Any]] = {}
    merged_rels: dict[str, list[Any]] = {}
    for out in outputs:
        if not isinstance(out, dict):
            continue
        raw_e = out.get("entities")
        if isinstance(raw_e, dict):
            for lbl, items in raw_e.items():
                if isinstance(items, list):
                    merged_ents.setdefault(lbl, []).extend(items)
        raw_r = out.get("relation_extraction") or out.get("relations")
        if isinstance(raw_r, dict):
            for lbl, items in raw_r.items():
                if isinstance(items, list):
                    merged_rels.setdefault(lbl, []).extend(items)
    merged: dict[str, Any] = {"entities": merged_ents}
    if merged_rels:
        merged["relation_extraction"] = merged_rels
    return merged


def _clean_gliner_entity(raw: str, rules: MergedLanguageRules) -> str:
    text = raw.replace("\u3000", " ").replace("\n", " ").strip()
    if not text or _OCR_SYMBOL_NOISE_RE.search(text):
        return ""
    if _FOOTNOTE_JUNK_RE.search(text):
        return ""
    # Strip trailing parenthetical abbreviation (`日本政府観光局（JNTO）` -> `日本政府観光局`)
    stripped_abbr = _PAREN_ABBR_SUFFIX_RE.sub("", text).strip()
    if len(stripped_abbr) >= 2:
        text = stripped_abbr
    # Strip dangling unclosed paren tail BEFORE and AFTER `_clean_phrase` (which strips trailing `）`)
    text = _strip_unbalanced_paren_tail(text)
    cleaned = _clean_phrase(text, rules)
    cleaned = _strip_unbalanced_paren_tail(cleaned)
    cleaned = _collapse_spaced_cjk(cleaned)
    cleaned = _clean_phrase(cleaned, rules)
    if not cleaned:
        return ""
    if _has_unbalanced_brackets(cleaned):
        return ""
    if _OCR_SYMBOL_NOISE_RE.search(cleaned) or _FOOTNOTE_JUNK_RE.search(cleaned):
        return ""
    if _NUMERIC_OR_MEASURE_RE.match(cleaned):
        return ""
    if _is_noise_entity(cleaned, rules):
        return ""
    if len(cleaned) > 48:
        return ""
    return cleaned


def _extract_deterministic_abbreviations(
    text: str,
    rules: MergedLanguageRules,
) -> tuple[list[EntityItem], list[RelationItem]]:
    """Extract high-precision `Full Name (ABBR)` / `正式名称（ABBR）` abbreviation pairs."""
    ents: list[EntityItem] = []
    rels: list[RelationItem] = []
    seen_pairs: set[tuple[str, str]] = set()

    for pat in rules.acronym_def_patterns:
        for full_raw, abbr_raw in pat.findall(text):
            full_clean = _clean_gliner_entity(full_raw, rules)
            abbr_clean = _clean_gliner_entity(abbr_raw, rules)
            if not full_clean or not abbr_clean:
                continue
            # Reject questionnaire/section item codes (E1, A1, B1, J2, F3)
            if _SURVEY_CODE_ABBR_RE.match(abbr_clean):
                continue
            # Reject single generic English words (`Computing`, `Materials`, `Engineering`)
            fl, al = full_clean.lower(), abbr_clean.lower()
            if fl in _GENERIC_EN_ABBR_EXPANSIONS:
                continue
            # Reject leading Japanese verb prefixes glued onto org names (`発行日本政府観光局`)
            if full_clean.startswith(("発行", "作成", "公表", "編集", "編著")):
                trimmed = full_clean[2:].strip()
                if len(trimmed) >= 2:
                    full_clean = trimmed
                    fl = full_clean.lower()
            if fl == al or (al, fl) in seen_pairs:
                continue
            seen_pairs.add((al, fl))

            inferred_type = _infer_entity_type_override(full_clean, "CONCEPT", rules)
            abbr_type = inferred_type if inferred_type == "ORG" else "TECH"
            ents.append(EntityItem(name=full_clean, entity_type=inferred_type, description=f"Expanded form of {abbr_clean}"))
            ents.append(EntityItem(name=abbr_clean, entity_type=abbr_type, description=f"Abbreviation for {full_clean}"))
            rels.append(
                RelationItem(
                    source=abbr_clean,
                    target=full_clean,
                    relation_type="ABBREVIATION_OF",
                    description=f"{abbr_clean} stands for {full_clean}",
                    weight=1.15,
                )
            )
    return ents, rels


def _is_self_substring_pair(src_norm: str, tgt_norm: str) -> bool:
    if src_norm == tgt_norm:
        return True
    if len(src_norm) >= 2 and len(tgt_norm) >= 2:
        if src_norm in tgt_norm or tgt_norm in src_norm:
            return True
    return False


def parse_gliner2_output(
    raw_output: dict[str, Any],
    *,
    source_text: str,
    config: LinkingConfig,
    languages: Sequence[str] | None = None,
    rules_dir: Path | str | None = None,
) -> KGExtractionResult:
    """Convert raw GLiNER2 `.extract()` output dict into cleaned `KGExtractionResult`."""
    rules = resolve_language_rules_for_text(source_text, languages=languages, rules_dir=rules_dir)
    label_map = {k.lower(): v.upper() for k, v in config.entity_label_map.items()}

    # 1) Entities: keep highest-confidence entity_type per normalized entity name
    ent_best: dict[str, tuple[float, EntityItem]] = {}
    raw_entities = raw_output.get("entities") or {}
    if isinstance(raw_entities, dict):
        for raw_label, items in raw_entities.items():
            mapped_type = label_map.get(str(raw_label).strip().lower(), "CONCEPT")
            if not isinstance(items, list):
                continue
            for item in items:
                if isinstance(item, dict):
                    raw_text = str(item.get("text") or "")
                    conf = float(item.get("confidence", 1.0))
                else:
                    raw_text = str(item or "")
                    conf = 1.0
                if conf < config.threshold:
                    continue
                clean = _clean_gliner_entity(raw_text, rules)
                if not clean:
                    continue
                fixed_type = _infer_entity_type_override(clean, mapped_type, rules)
                norm = clean.lower()
                prev = ent_best.get(norm)
                if prev is None or conf > prev[0]:
                    ent_best[norm] = (
                        conf,
                        EntityItem(
                            name=clean,
                            entity_type=fixed_type,
                            description=f"GLiNER2 {fixed_type.lower()} (conf={conf:.2f})",
                        ),
                    )

    # 2) Semantic relations with confidence, endpoint, footnote, and type-compatibility gating
    rel_best: dict[tuple[str, str, str], tuple[float, RelationItem]] = {}
    raw_rels = raw_output.get("relation_extraction") or raw_output.get("relations") or {}
    ep_min = max(0.0, min(config.endpoint_min_confidence, config.threshold))
    unseen_ep_min = max(0.65, config.endpoint_min_confidence)
    if isinstance(raw_rels, dict):
        for raw_rel_type, items in raw_rels.items():
            rel_type = _normalize_relation_type(raw_rel_type)
            if not isinstance(items, list):
                continue
            for item in items:
                head_text = ""
                tail_text = ""
                head_conf = 1.0
                tail_conf = 1.0
                rel_conf = 1.0
                if isinstance(item, dict):
                    head = item.get("head")
                    tail = item.get("tail")
                    if isinstance(head, dict):
                        head_text = str(head.get("text") or "")
                        head_conf = float(head.get("confidence", 1.0))
                    else:
                        head_text = str(head or "")
                    if isinstance(tail, dict):
                        tail_text = str(tail.get("text") or "")
                        tail_conf = float(tail.get("confidence", 1.0))
                    else:
                        tail_text = str(tail or "")
                    rel_conf = float(item.get("confidence", min(head_conf, tail_conf)))
                elif isinstance(item, (list, tuple)) and len(item) >= 2:
                    head_text = str(item[0] or "")
                    tail_text = str(item[1] or "")
                else:
                    continue

                if rel_conf < config.relation_threshold or head_conf < ep_min or tail_conf < ep_min:
                    continue
                src_clean = _clean_gliner_entity(head_text, rules)
                tgt_clean = _clean_gliner_entity(tail_text, rules)
                if not src_clean or not tgt_clean:
                    continue
                src_norm = src_clean.lower()
                tgt_norm = tgt_clean.lower()
                if rel_type != "ABBREVIATION_OF" and _is_self_substring_pair(src_norm, tgt_norm):
                    continue
                if src_norm == tgt_norm:
                    continue
                if _is_footnote_compilation_false_relation(rel_type, src_clean, tgt_clean, source_text):
                    continue

                # Determine endpoint types; only auto-promote unseen endpoints if high confidence
                if src_norm in ent_best:
                    src_type = ent_best[src_norm][1].entity_type
                else:
                    if head_conf < unseen_ep_min:
                        continue
                    src_type = _infer_entity_type_override(src_clean, "CONCEPT", rules)

                if tgt_norm in ent_best:
                    tgt_type = ent_best[tgt_norm][1].entity_type
                else:
                    if tail_conf < unseen_ep_min:
                        continue
                    tgt_type = _infer_entity_type_override(tgt_clean, "CONCEPT", rules)

                if not _is_relation_type_compatible(rel_type, src_type, tgt_type):
                    continue

                # Ensure validated endpoints are present in entity map
                if src_norm not in ent_best:
                    ent_best[src_norm] = (
                        head_conf,
                        EntityItem(
                            name=src_clean,
                            entity_type=src_type,
                            description=f"GLiNER2 relation endpoint (conf={head_conf:.2f})",
                        ),
                    )
                if tgt_norm not in ent_best:
                    ent_best[tgt_norm] = (
                        tail_conf,
                        EntityItem(
                            name=tgt_clean,
                            entity_type=tgt_type,
                            description=f"GLiNER2 relation endpoint (conf={tail_conf:.2f})",
                        ),
                    )

                rkey = (src_norm, rel_type, tgt_norm)
                weight = round(max(0.5, min(1.3, 0.5 + 0.8 * rel_conf)), 4)
                prev_r = rel_best.get(rkey)
                if prev_r is None or rel_conf > prev_r[0]:
                    rel_best[rkey] = (
                        rel_conf,
                        RelationItem(
                            source=ent_best[src_norm][1].name,
                            target=ent_best[tgt_norm][1].name,
                            relation_type=rel_type,
                            description=f"GLiNER2 {rel_type} (conf={rel_conf:.2f})",
                            weight=weight,
                        ),
                    )

    # 3) Merge deterministic high-precision abbreviation pairs if enabled
    if config.keep_abbreviation_relations:
        abbr_ents, abbr_rels = _extract_deterministic_abbreviations(source_text, rules)
        # First ensure expanded forms inherit GLiNER2 types if already recognized
        full_types: dict[str, str] = {}
        for rel in abbr_rels:
            fn = rel.target.lower()
            an = rel.source.lower()
            if fn in ent_best:
                full_types[an] = ent_best[fn][1].entity_type
        for ent in abbr_ents:
            norm = ent.normalized_name
            inherited = full_types.get(norm)
            if inherited and inherited != "CONCEPT":
                ent = EntityItem(name=ent.name, entity_type=inherited, description=ent.description)
            if norm not in ent_best:
                ent_best[norm] = (0.95, ent)
            elif ent_best[norm][1].entity_type == "TECH" and ent.entity_type == "ORG":
                # Upgrade generic TECH acronym to ORG when expansion is an organization
                ent_best[norm] = (
                    max(ent_best[norm][0], 0.95),
                    EntityItem(name=ent_best[norm][1].name, entity_type="ORG", description=ent.description),
                )
        for rel in abbr_rels:
            rkey = (rel.source.lower(), rel.relation_type, rel.target.lower())
            if rkey not in rel_best:
                rel_best[rkey] = (0.95, rel)

    # Rank and cap entities & relations
    ranked_ents = sorted(ent_best.items(), key=lambda kv: kv[1][0], reverse=True)[: config.max_entities_per_chunk]
    kept_norms = {k for k, _ in ranked_ents}
    entities = [item for _, (_, item) in ranked_ents]

    ranked_rels = sorted(rel_best.items(), key=lambda kv: kv[1][0], reverse=True)
    relations: list[RelationItem] = []
    for (src_norm, _rtype, tgt_norm), (_, rel_item) in ranked_rels:
        if src_norm in kept_norms and tgt_norm in kept_norms:
            relations.append(rel_item)
            if len(relations) >= config.max_relations_per_chunk:
                break

    return KGExtractionResult(entities=entities, relations=relations)


class GLiNER2KGExtractor:
    """Multilingual entity & relation extractor powered by `gliner2` (`fastino/gliner2.5-multi-v1`)."""

    def __init__(
        self,
        config: LinkingConfig,
        *,
        languages: Sequence[str] | None = None,
        rules_dir: Path | str | None = None,
        model: Any | None = None,
    ) -> None:
        self.config = config
        self.languages = tuple(languages) if languages else ("auto",)
        self.rules_dir = rules_dir
        self._model: Any = model
        self._schema: Any = None
        self._entity_only_schema: Any = None
        self.active_device: str = "cpu"

    def _ensure_loaded(self) -> Any:
        if self._model is not None:
            if self._schema is None:
                self._schema = self._build_schema(self._model, include_relations=True)
            if self._entity_only_schema is None:
                self._entity_only_schema = self._build_schema(self._model, include_relations=False)
            return self._model

        try:
            import torch
            from gliner2 import AutoExtractor  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "GLiNER2 is not installed. Install Stage-2 KG linking support with:\n"
                '  uv pip install "gliner2[local]" "huggingface-hub>=0.20,<2.0"\n'
                'Or: pip install "doc-rag[kg-gliner]"'
            ) from exc

        req_dev = (self.config.device or "auto").strip().lower()
        if req_dev == "auto":
            target_device = "cuda" if torch.cuda.is_available() else "cpu"
        elif req_dev == "cuda":
            target_device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            target_device = "cpu"

        logger.info("Loading GLiNER2 model '%s' on %s ...", self.config.model, target_device)
        model = AutoExtractor.from_pretrained(self.config.model)
        if hasattr(model, "set_word_splitter"):
            model.set_word_splitter(CJKTokenSplitter())
        if target_device == "cuda" and hasattr(model, "to"):
            model = model.to("cuda")
        if hasattr(model, "eval"):
            model.eval()

        self._model = model
        self.active_device = target_device
        self._schema = self._build_schema(model, include_relations=True)
        self._entity_only_schema = self._build_schema(model, include_relations=False)
        return self._model

    def _build_schema(self, model: Any, *, include_relations: bool = True) -> Any:
        ent_labels = list(self.config.entity_label_map.keys())
        rel_labels = list(self.config.relation_labels)
        schema = model.create_schema().entities(ent_labels)
        if include_relations and rel_labels:
            schema = schema.relations(rel_labels)
        return schema

    def _run_model_subbatch(
        self,
        model: Any,
        sub_texts: list[str],
        *,
        schema: Any,
        batch_size: int,
        decode_thr: float,
    ) -> list[dict[str, Any]]:
        """Run one GLiNER2 sub-batch with CUDA bfloat16 autocast and automatic OOM fallback."""
        use_cuda_amp = self.active_device == "cuda"
        if use_cuda_amp:
            import torch
            amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            ctx = torch.amp.autocast("cuda", dtype=amp_dtype)
        else:
            from contextlib import nullcontext
            ctx = nullcontext()

        def _call(texts_in: list[str], bs: int) -> list[dict[str, Any]]:
            if hasattr(model, "batch_extract"):
                return list(
                    model.batch_extract(
                        texts_in,
                        schema,
                        batch_size=bs,
                        threshold=decode_thr,
                        include_confidence=True,
                    )
                )
            return [
                model.extract(
                    t,
                    schema,
                    threshold=decode_thr,
                    include_confidence=True,
                )
                for t in texts_in
            ]

        try:
            with ctx:
                return _call(sub_texts, batch_size)
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower() or not use_cuda_amp:
                raise
            import torch

            logger.warning(
                "GLiNER2 CUDA OOM on sub-batch of %d windows (batch_size=%d); retrying one window at a time.",
                len(sub_texts),
                batch_size,
            )
            torch.cuda.empty_cache()
            outputs: list[dict[str, Any]] = []
            for single in sub_texts:
                try:
                    with ctx:
                        outputs.extend(_call([single[:750]], 1))
                except RuntimeError as inner_exc:
                    if "out of memory" not in str(inner_exc).lower():
                        raise
                    torch.cuda.empty_cache()
                    outputs.append({})
            return outputs

    def extract_batch(
        self,
        texts: list[str],
        *,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> list[KGExtractionResult]:
        if not texts:
            return []
        model = self._ensure_loaded()
        results: list[KGExtractionResult] = [KGExtractionResult() for _ in texts]

        # Build full-chunk overlapping windows; route dense table windows to entity-only schema
        prose_jobs: list[tuple[int, str]] = []
        table_jobs: list[tuple[int, str]] = []
        for idx, raw_text in enumerate(texts):
            windows = _prepare_gliner_windows(raw_text, window_chars=950, overlap_chars=120, max_windows=3)
            for win_text, is_table_heavy in windows:
                if is_table_heavy and self.config.skip_table_relations:
                    table_jobs.append((idx, win_text))
                else:
                    prose_jobs.append((idx, win_text))

        if not prose_jobs and not table_jobs:
            return results

        # Pass the lower threshold to GLiNER2 so per-task gating happens cleanly in parse_gliner2_output
        decode_thr = max(
            0.20,
            min(
                self.config.threshold,
                self.config.relation_threshold,
                self.config.endpoint_min_confidence,
            ),
        )
        batch_size = max(1, self.config.batch_size)
        sub_step = max(batch_size * 4, 64)
        total_jobs = len(prose_jobs) + len(table_jobs)
        completed_jobs = 0
        per_chunk_outputs: dict[int, list[dict[str, Any]]] = {}

        def _execute_jobs(jobs: list[tuple[int, str]], schema: Any) -> None:
            nonlocal completed_jobs
            for start in range(0, len(jobs), sub_step):
                batch_jobs = jobs[start : start + sub_step]
                sub_texts = [t for _, t in batch_jobs]
                raw_outs = self._run_model_subbatch(
                    model,
                    sub_texts,
                    schema=schema,
                    batch_size=batch_size,
                    decode_thr=decode_thr,
                )
                for (chunk_idx, _), raw_out in zip(batch_jobs, raw_outs):
                    per_chunk_outputs.setdefault(chunk_idx, []).append(
                        raw_out if isinstance(raw_out, dict) else {}
                    )
                completed_jobs += len(batch_jobs)
                if on_progress and total_jobs >= 256:
                    if completed_jobs == total_jobs or completed_jobs % 256 < sub_step:
                        on_progress(completed_jobs, total_jobs)

        if prose_jobs:
            _execute_jobs(prose_jobs, self._schema)
        if table_jobs:
            _execute_jobs(table_jobs, self._entity_only_schema)

        for idx, win_outs in per_chunk_outputs.items():
            merged = _merge_raw_gliner_outputs(win_outs)
            results[idx] = parse_gliner2_output(
                merged,
                source_text=texts[idx],
                config=self.config,
                languages=self.languages,
                rules_dir=self.rules_dir,
            )
        return results


class KnowledgeGraphLinker:
    """Stage-2 KG Linker: refines entities & semantic relations on an existing KnowledgeGraphStore."""

    def __init__(
        self,
        config: AppConfig,
        *,
        store: KnowledgeGraphStore | None = None,
        embedding_client: EmbeddingClient | None = None,
        llm_client: LLMClient | None = None,
        gliner_extractor: GLiNER2KGExtractor | None = None,
    ) -> None:
        self.config = config
        self._owns_store = store is None
        self._owns_emb = embedding_client is None
        self._owns_llm = llm_client is None

        if store is None and not config.paths.db_path.exists():
            raise FileNotFoundError(
                f"Knowledge Graph DB not found at {config.paths.db_path}. Run `doc-rag index <folder>` first."
            )

        self.store = store or KnowledgeGraphStore(
            db_path=config.paths.db_path,
            embedding_dim=config.embedding.dimension,
        )
        self.config.embedding.dimension = self.store.embedding_dim
        self.embedding_client = embedding_client or EmbeddingClient(config.embedding)
        self.llm_client = llm_client
        self._gliner_extractor = gliner_extractor

    def close(self) -> None:
        if self._owns_store:
            self.store.close()
        if self._owns_emb:
            self.embedding_client.close()
        if self._owns_llm and self.llm_client is not None:
            self.llm_client.close()

    def __enter__(self) -> "KnowledgeGraphLinker":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _doc_link_fingerprint(self, file_hash: str) -> str:
        lcfg = self.config.linking
        model_id = lcfg.model if lcfg.backend == "gliner2" else (
            self.config.llm.model if lcfg.backend == "llm" else "heuristic"
        )
        return f"{file_hash}|{lcfg.backend}|{model_id}|{lcfg.threshold:.2f}|{lcfg.relation_threshold:.2f}|{_LINKER_PIPELINE_VERSION}"

    def _extract_document_kg(
        self,
        chunk_rows: list[dict[str, Any]],
    ) -> tuple[dict[int, list[EntityItem]], dict[int, list[RelationItem]], str]:
        """Extract KG entities & relations for all chunks of a single document."""
        backend = self.config.linking.backend
        chunk_entities: dict[int, list[EntityItem]] = {}
        chunk_relations: dict[int, list[RelationItem]] = {}

        if backend == "gliner2":
            if self._gliner_extractor is None:
                self._gliner_extractor = GLiNER2KGExtractor(
                    self.config.linking,
                    languages=self.config.indexing.kg_languages,
                    rules_dir=self.config.indexing.kg_language_rules_dir or None,
                )
            texts = [str(r["content"]) for r in chunk_rows]
            kg_results = self._gliner_extractor.extract_batch(texts)
            active_dev = self._gliner_extractor.active_device
            for row, res in zip(chunk_rows, kg_results):
                cid = int(row["chunk_id"])
                chunk_entities[cid] = res.entities
                chunk_relations[cid] = res.relations
            return chunk_entities, chunk_relations, active_dev

        if backend == "llm":
            if self.llm_client is None:
                self.llm_client = LLMClient(self.config.llm)
                self._owns_llm = True
            idx_cfg = self.config.indexing.model_copy(
                update={
                    "extract_kg_with_llm": True,
                    "max_entities_per_chunk": self.config.linking.max_entities_per_chunk,
                }
            )
            extractor = KnowledgeGraphExtractor(llm_client=self.llm_client, config=idx_cfg)
            chunk_records = [
                ChunkRecord(
                    chunk_index=int(r["chunk_index"]),
                    content=str(r["content"]),
                    chunk_id=int(r["chunk_id"]),
                    doc_id=int(r["doc_id"]),
                    position=SourcePosition(
                        file_path=str(r["file_path"]),
                        file_name=str(r["file_name"]),
                        page_or_sheet=str(r["page_or_sheet"]),
                        section_title=str(r["section_title"]),
                        start_line=int(r["start_line"]),
                        end_line=int(r["end_line"]),
                        char_start=int(r["char_start"]),
                        char_end=int(r["char_end"]),
                    ),
                )
                for r in chunk_rows
            ]
            concurrency = idx_cfg.effective_kg_concurrency(self.config.llm)
            kg_results = extractor.extract_chunks(chunk_records, concurrency=concurrency)
            for row, res in zip(chunk_rows, kg_results):
                cid = int(row["chunk_id"])
                chunk_entities[cid] = res.entities
                chunk_relations[cid] = res.relations
            return chunk_entities, chunk_relations, self.config.llm.device

        # `heuristic` backend
        for row in chunk_rows:
            cid = int(row["chunk_id"])
            res = extract_kg_heuristic(
                str(row["content"]),
                section_title=str(row["section_title"]),
                max_entities=self.config.linking.max_entities_per_chunk,
                languages=self.config.indexing.kg_languages,
                rules_dir=self.config.indexing.kg_language_rules_dir or None,
            )
            chunk_entities[cid] = res.entities
            chunk_relations[cid] = res.relations
        return chunk_entities, chunk_relations, "cpu"

    def link_database(
        self,
        *,
        force: bool = False,
        file_filter: str = "",
        on_progress: Callable[[str], None] | None = None,
    ) -> LinkSummary:
        """Run Stage-2 KG linking over indexed documents in the database."""
        t0 = time.perf_counter()
        lcfg = self.config.linking
        stats_before = self.store.get_stats()
        docs = self.store.list_documents()
        if file_filter:
            needle = file_filter.strip().lower()
            docs = [
                d
                for d in docs
                if needle in str(d["file_name"]).lower() or needle in str(d["file_path"]).lower()
            ]

        model_label = lcfg.model if lcfg.backend == "gliner2" else (
            self.config.llm.model if lcfg.backend == "llm" else "heuristic"
        )
        summary = LinkSummary(
            db_path=str(self.store.db_path),
            backend=lcfg.backend,
            model=model_label,
            device=lcfg.device,
            documents_total=len(docs),
            entities_before=int(stats_before["entities"]),
            relations_before=int(stats_before["relations"]),
        )

        active_device = lcfg.device
        for doc in docs:
            doc_id = int(doc["id"])
            file_name = str(doc["file_name"])
            file_hash = str(doc["file_hash"])
            fp_key = f"link_fp:{doc_id}"
            expected_fp = self._doc_link_fingerprint(file_hash)

            if not force and self.store.get_meta_value(fp_key) == expected_fp:
                summary.documents_skipped += 1
                if on_progress:
                    on_progress(f"Skipped (already linked): {file_name}")
                continue

            try:
                chunk_rows = self.store.get_document_chunks(doc_id)
                if not chunk_rows:
                    summary.documents_skipped += 1
                    continue

                if on_progress:
                    on_progress(
                        f"Linking ({lcfg.backend}): {file_name} ({len(chunk_rows)} chunks)"
                    )

                doc_t0 = time.perf_counter()
                chunk_entities, chunk_relations, active_device = self._extract_document_kg(chunk_rows)

                # Collect unique entities & embed only those not already in vec_entities
                unique_entities: dict[str, EntityItem] = {}
                for ents in chunk_entities.values():
                    for ent in ents:
                        unique_entities.setdefault(ent.normalized_name, ent)
                for rels in chunk_relations.values():
                    for rel in rels:
                        sn = " ".join(rel.source.strip().lower().split())
                        tn = " ".join(rel.target.strip().lower().split())
                        if sn and sn not in unique_entities:
                            unique_entities[sn] = EntityItem(name=rel.source, entity_type="CONCEPT")
                        if tn and tn not in unique_entities:
                            unique_entities[tn] = EntityItem(name=rel.target, entity_type="CONCEPT")

                existing_norms = self.store.get_existing_entity_norms(list(unique_entities.keys()))
                missing_keys = [k for k in unique_entities if k not in existing_norms]
                entity_embeddings: dict[str, list[float]] = {}
                if missing_keys:
                    ent_texts = [
                        f"{unique_entities[k].name} ({unique_entities[k].entity_type})".strip()
                        for k in missing_keys
                    ]
                    vecs = self.embedding_client.embed_texts(ent_texts)
                    entity_embeddings = dict(zip(missing_keys, vecs))

                n_ents, n_rels = self.store.replace_document_kg(
                    doc_id=doc_id,
                    chunk_entities=chunk_entities,
                    chunk_relations=chunk_relations,
                    entity_embeddings=entity_embeddings,
                )
                self.store.set_meta(fp_key, expected_fp)

                summary.documents_linked += 1
                summary.chunks_processed += len(chunk_rows)
                if on_progress:
                    dt_doc = time.perf_counter() - doc_t0
                    on_progress(
                        f"  Linked {file_name}: {n_ents} entities, {n_rels} relations ({dt_doc:.1f}s)"
                    )
            except Exception as exc:
                logger.exception("Failed linking %s", file_name)
                summary.failed.append({"file": file_name, "error": str(exc)})

        if summary.documents_linked > 0:
            self.store.set_meta("kg_linker_backend", lcfg.backend)
            self.store.set_meta("kg_linker_model", model_label)

        stats_after = self.store.get_stats()
        summary.device = active_device
        summary.entities_after = int(stats_after["entities"])
        summary.relations_after = int(stats_after["relations"])
        summary.relation_types = self.store.get_relation_type_counts()
        summary.elapsed_seconds = time.perf_counter() - t0
        return summary
