"""Knowledge Graph entity and relation extractor (MiniCPM5 via llama.cpp + heuristic fallback).

Includes four built-in throughput optimizations:
1. Chunk batching/windowing: merges adjacent chunks into one KG LLM call while preserving
   exact chunk-level entity & relation attribution.
2. Compact JSON schema + OpenAI-compatible `response_format` enforcement for fewer generated
   tokens and near-zero JSON parse failures.
3. Smart hybrid routing (fast local heuristic for very short, non-prose, or dense Markdown
   table chunks) plus SHA-256 content-hash deduplication caching.
4. Parallel LLM KG extraction via `ThreadPoolExecutor` for multi-slot `llama-server` backends.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from doc_rag.config import IndexingConfig
from doc_rag.kg.languages import MergedLanguageRules, resolve_language_rules_for_text
from doc_rag.llm.client import LLMClient
from doc_rag.models import ChunkRecord, EntityItem, KGExtractionResult, RelationItem

logger = logging.getLogger(__name__)

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)
_CAPITALIZED_PHRASE_RE = re.compile(
    r"\b([A-Z][A-Za-z0-9_'-]+(?:\s+(?:(?:&|and|of|for)\s+)?[A-Z][A-Za-z0-9_'-]+){0,3})\b"
)
_BACKTICK_TERM_RE = re.compile(r"`([A-Za-z0-9_./:-]{2,50})`")
_HEADING_RE = re.compile(r"^#{1,6}\s+(.+)$", re.MULTILINE)
_TABLE_LINE_RE = re.compile(r"^\|(.+)\|\s*$", re.MULTILINE)
_TOKEN_RE = re.compile(
    r"[A-Za-z0-9_]+|[\u30a0-\u30ff\u30fc\u4e00-\u9fff\u3005]+|[\u3040-\u309f]+"
)
_FILENAME_NOISE_RE = re.compile(
    r"\.(?:pdf|docx?|xlsx?|pptx?|txt|md|csv|html?|xml|json|ya?ml|png|jpe?g|gif|svg)$",
    re.IGNORECASE,
)
_ALL_CAPS_ACRONYM_RE = re.compile(r"^[A-Z][A-Z0-9]{1,9}(?:[-/][A-Z0-9]{1,6})?$")
_ASCII_WORD_CHAR_RE = re.compile(r"[a-z0-9_]")

_KG_VERBOSE_SYSTEM_PROMPT = (
    "You extract a compact Knowledge Graph from a document chunk. "
    "Respond with STRICT JSON only — no markdown fences, no commentary. "
    'Schema: {"entities": [{"name": "...", "type": "PERSON|ORG|PRODUCT|TECH|METRIC|LOCATION|CONCEPT", '
    '"description": "..."}], '
    '"relations": [{"source": "...", "target": "...", "type": "UPPER_SNAKE_RELATION", "description": "..."}]}. '
    "Keep entity names canonical and concise. Only include facts explicitly stated in the text."
)

_KG_COMPACT_SYSTEM_PROMPT = (
    "Extract a compact Knowledge Graph from the text. Output STRICT JSON only.\n"
    'Format: {"e":[["Name","TYPE"]],"r":[["Source","RELATION","Target"]]}\n'
    "TYPE: PERSON, ORG, PRODUCT, TECH, METRIC, LOCATION, CONCEPT.\n"
    "RELATION: short UPPER_SNAKE_CASE verb. Canonical concise names. Only explicitly stated facts."
)

_KG_COMPACT_RESPONSE_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "kg_compact",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "e": {
                    "type": "array",
                    "items": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 2,
                        "maxItems": 2,
                    },
                },
                "r": {
                    "type": "array",
                    "items": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 3,
                        "maxItems": 3,
                    },
                },
            },
            "required": ["e", "r"],
            "additionalProperties": False,
        },
    },
}

_KG_VERBOSE_RESPONSE_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "kg_verbose",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "entities": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "type": {"type": "string"},
                            "description": {"type": "string"},
                        },
                        "required": ["name", "type"],
                        "additionalProperties": False,
                    },
                },
                "relations": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "source": {"type": "string"},
                            "target": {"type": "string"},
                            "type": {"type": "string"},
                            "description": {"type": "string"},
                        },
                        "required": ["source", "target", "type"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["entities", "relations"],
            "additionalProperties": False,
        },
    },
}


@dataclass(slots=True)
class KGExtractionStats:
    """Counters summarizing how KG extraction executed for a file or session."""

    total_chunks: int = 0
    llm_batches: int = 0
    llm_calls: int = 0
    cache_hits: int = 0
    heuristic_routed: int = 0
    fallback_chunks: int = 0


def should_use_heuristic_routing(text: str, config: IndexingConfig) -> tuple[bool, str]:
    """Decide whether a chunk should bypass the LLM and use fast local heuristic KG extraction."""
    if not config.kg_smart_routing:
        return (False, "")

    stripped = text.strip()
    if len(stripped) < max(0, config.kg_min_chunk_chars):
        return (True, "short")

    # Skip pure numeric/code/punctuation chunks with minimal prose
    alpha_chars = sum(1 for ch in stripped if ch.isalpha())
    if alpha_chars < 40:
        return (True, "non_prose")

    if config.kg_skip_tables:
        non_empty_lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
        if non_empty_lines:
            table_lines = sum(
                1 for ln in non_empty_lines if ln.startswith("|") and ln.endswith("|") and ln.count("|") >= 2
            )
            if (table_lines / len(non_empty_lines)) >= 0.65:
                return (True, "table")

    return (False, "")


def _normalize_heading_entity(raw_heading: str, rules: MergedLanguageRules) -> str:
    """Clean a Markdown heading / section title and unwrap sheet/section wrappers."""
    # Preserve quotes/brackets until heading_unwrap runs (e.g. `Sheet 'Roadmap'`, `シート「計画」`)
    clean = " ".join(raw_heading.replace("\u3000", " ").strip().strip("*_#:-").split())
    if not clean:
        return ""
    for pat in rules.heading_unwrap:
        m = pat.match(clean)
        if m:
            clean = " ".join(m.group(1).strip().split())
            break
    return clean.strip(rules.trim_chars or "*_#:-").strip()


def _is_noise_entity(clean: str, rules: MergedLanguageRules) -> bool:
    """Return True if `clean` is structural, positional, filename, boilerplate, or stopword noise."""
    if len(clean) < 2 or len(clean) > 64:
        return True
    low = clean.lower()
    if low in rules.stop_entities or low.isdigit():
        return True
    for pat in rules.structural_noise:
        if pat.match(clean):
            return True
    if _FILENAME_NOISE_RE.search(clean):
        return True
    if any(marker in low for marker in rules.boilerplate_contains):
        return True
    # Reject punctuation-heavy or non-alphanumeric junk (note: Kanji/Kana return True for isalnum)
    alnum_cnt = sum(1 for ch in clean if ch.isalnum())
    if alnum_cnt < 2 or (alnum_cnt / len(clean)) < 0.5:
        return True
    return False


def _is_sentence_start(text: str, pos: int) -> bool:
    """Check whether character offset `pos` starts a sentence, line, heading, bullet, or table cell."""
    i = pos - 1
    while i >= 0 and text[i] in " \t\u3000\"'\u201c\u2018([*-_\u2022「『【（":
        i -= 1
    if i < 0:
        return True
    if text[i] in "\n\r.!?:;|#。！？：；":
        return True
    # Numbered list prefix like `1)` or `1.`
    if text[i] in (")", "）") and i > 0 and text[i - 1].isdigit():
        return True
    return False


def _clean_phrase(raw: str, rules: MergedLanguageRules) -> str:
    """Trim punctuation and leading/trailing stop/connector words from a candidate phrase."""
    trim = rules.trim_chars or "*_#:-,.;|\"'\u201c\u201d\u2018\u2019()[]"
    clean = " ".join(raw.replace("\u3000", " ").strip().strip(trim).split())
    if not clean:
        return ""
    parts = clean.split()
    if len(parts) > 1:
        while len(parts) > 1 and parts[0].lower() in rules.leading_strip_words:
            parts.pop(0)
        while len(parts) > 1 and parts[-1].lower() in rules.trailing_connectors:
            parts.pop()
        return " ".join(parts)
    # For non-spaced scripts (e.g. Japanese), trim multi-char trailing relational phrases
    if not clean.isascii():
        for suffix in ("について", "における", "に対する", "による", "として", "など"):
            if clean.endswith(suffix) and len(clean) - len(suffix) >= 2:
                clean = clean[: -len(suffix)].strip(trim)
    return clean


def _has_intrinsic_entity_shape(term: str, rules: MergedLanguageRules) -> bool:
    """Return True if a single token has acronym, CamelCase, standard-code, or tech-identifier shape."""
    if _ALL_CAPS_ACRONYM_RE.match(term):
        return True
    for pat in rules.tech_patterns:
        if pat.fullmatch(term):
            return True
    has_alpha = any(ch.isalpha() for ch in term)
    has_digit = any(ch.isdigit() for ch in term)
    if has_alpha and has_digit:
        return True
    return False


def _infer_heuristic_entity_type(
    name: str,
    rules: MergedLanguageRules,
    default: str = "CONCEPT",
) -> str:
    if default == "SECTION":
        return "SECTION"
    for pat in rules.metric_patterns:
        if pat.search(name):
            return "METRIC"
    for pat in rules.org_patterns:
        if pat.search(name):
            return "ORG"
    if default and default != "CONCEPT":
        return default
    for pat in rules.tech_patterns:
        if pat.fullmatch(name):
            return "TECH"
    return default


def _entity_in_text(norm_name: str, text_lower: str) -> bool:
    """Boundary-aware check for whether a normalized entity appears in a lowercased sentence/row.

    Uses ASCII word boundaries only on ASCII edges so English tokens avoid partial-word matches
    (`soc` != `social`) while Japanese/CJK entities match cleanly inside unspaced prose.
    """
    if not norm_name or norm_name not in text_lower:
        return False
    left = r"(?<![a-z0-9_])" if _ASCII_WORD_CHAR_RE.match(norm_name[0]) else ""
    right = r"(?![a-z0-9_])" if _ASCII_WORD_CHAR_RE.match(norm_name[-1]) else ""
    if not left and not right:
        return True
    return re.search(f"{left}{re.escape(norm_name)}{right}", text_lower) is not None


def extract_kg_heuristic(
    text: str,
    section_title: str = "",
    max_entities: int = 12,
    *,
    languages: Sequence[str] | None = None,
    rules_dir: Path | str | None = None,
) -> KGExtractionResult:
    """Fast deterministic KG extractor driven by per-language TOML rule configs (`en.toml`, `ja.toml`, ...).

    Filters structural/positional mega-hubs (`Page 1`, `第1章`, `表1`, `Theorem`, sentence-initial
    stopwords), extracts technical identifiers, standards, organizations, Japanese compounds/Katakana,
    acronym definitions, table-row subjects, and multi-word/mid-sentence proper nouns, and builds
    sentence/row-scoped relations instead of anchoring everything to a global section/page hub.
    """
    probe_text = f"{section_title}\n{text}" if section_title else text
    rules = resolve_language_rules_for_text(
        probe_text,
        languages=languages,
        rules_dir=rules_dir,
    )

    candidates: dict[str, EntityItem] = {}
    scores: dict[str, float] = {}
    counts: dict[str, int] = {}
    first_order: dict[str, int] = {}
    section_norms: set[str] = set()
    seq = 0

    def _add(
        name: str,
        etype: str,
        desc: str = "",
        *,
        priority: float = 1.5,
        is_heading: bool = False,
    ) -> str | None:
        nonlocal seq
        clean = (
            _normalize_heading_entity(name, rules)
            if is_heading
            else _clean_phrase(name, rules)
        )
        if _is_noise_entity(clean, rules):
            return None
        norm = clean.lower()
        if is_heading and norm in rules.generic_table_headers:
            return None
        counts[norm] = counts.get(norm, 0) + 1
        inferred_type = _infer_heuristic_entity_type(clean, rules, default=etype)
        if norm not in candidates:
            # Cap SECTION entities so headings do not crowd out domain concepts
            if is_heading and len(section_norms) >= 2:
                return None
            candidates[norm] = EntityItem(name=clean, entity_type=inferred_type, description=desc)
            scores[norm] = priority
            first_order[norm] = seq
            seq += 1
            if is_heading:
                section_norms.add(norm)
        else:
            scores[norm] = max(scores[norm], priority)
            # Upgrade generic CONCEPT to a more specific non-SECTION type if discovered
            existing = candidates[norm]
            if existing.entity_type == "CONCEPT" and inferred_type not in ("CONCEPT", "SECTION"):
                existing.entity_type = inferred_type
            if not is_heading and norm in section_norms:
                # Entity also appears in body text; treat as domain concept rather than pure heading
                section_norms.discard(norm)
                if existing.entity_type == "SECTION":
                    existing.entity_type = inferred_type if inferred_type != "SECTION" else "CONCEPT"
        return norm

    # 1) Meaningful non-generic headings (drops `Page N`, `第1章`, `表1`, raw filenames)
    if section_title:
        _add(section_title, "SECTION", "Document section heading", priority=1.4, is_heading=True)
    for h in _HEADING_RE.findall(text):
        _add(h, "SECTION", "Markdown heading", priority=1.4, is_heading=True)

    # Strip filename heading lines (e.g. `# report.pdf`) so filename fragments don't leak into body extractors
    body_text = "\n".join(
        ln
        for ln in text.splitlines()
        if not (ln.lstrip().startswith("#") and _FILENAME_NOISE_RE.search(ln.strip()))
    )

    # 2) Backtick code/technical identifiers
    for term in _BACKTICK_TERM_RE.findall(body_text):
        _add(term, "TECH", "Code or technical identifier", priority=3.2)

    # 3) Explicit acronym definitions: `Full Name (ACRONYM)` / `正式名称（ACRONYM）` & reverse
    explicit_rels: list[tuple[str, str, str, str, float]] = []
    for pat in rules.acronym_def_patterns:
        for full_name, abbr in pat.findall(body_text):
            n_full = _add(full_name, "CONCEPT", f"Expanded form of {abbr}", priority=3.2)
            n_abbr = _add(abbr, "TECH", f"Abbreviation for {full_name.strip()}", priority=3.2)
            if n_full and n_abbr and n_full != n_abbr:
                explicit_rels.append(
                    (n_abbr, "ABBREVIATION_OF", n_full, f"{abbr} stands for {full_name.strip()}", 1.2)
                )

    for pat in rules.acronym_rev_def_patterns:
        for abbr, expansion in pat.findall(body_text):
            exp_clean = expansion.strip()
            exp_words = exp_clean.split()
            valid_expansion = (2 <= len(exp_words) <= 8) or (
                not exp_clean.isascii() and 2 <= len(exp_clean) <= 30
            )
            if valid_expansion:
                n_abbr = _add(abbr, "TECH", f"Defined as {exp_clean}", priority=3.0)
                n_exp = _add(exp_clean, "CONCEPT", f"Definition of {abbr}", priority=2.4)
                if n_abbr and n_exp and n_abbr != n_exp:
                    explicit_rels.append(
                        (n_abbr, "ABBREVIATION_OF", n_exp, f"{abbr} means {exp_clean}", 1.1)
                    )

    # 4) Language-configured regex extractors (standards, tech identifiers, Japanese orgs/compounds/Katakana)
    #    Use span-overlap suppression ordered by (priority DESC, span length DESC) so compound
    #    entities (e.g. `株式会社サンプル`, `セキュリティ対策`) do not split into noisy sub-spans.
    extractor_matches: list[tuple[float, int, int, int, str, str, str]] = []
    for ex in rules.extractors:
        for m in ex.pattern.finditer(body_text):
            grp_idx = 1 if m.lastindex and m.lastindex >= 1 else 0
            raw_val = m.group(grp_idx)
            if not raw_val:
                continue
            if ex.reject_regex is not None and ex.reject_regex.search(raw_val.strip()):
                continue
            s, e = m.span(grp_idx)
            extractor_matches.append((ex.priority, e - s, s, e, raw_val, ex.entity_type, ex.description))

    extractor_matches.sort(key=lambda item: (item[0], item[1], -item[2]), reverse=True)
    covered_spans: list[tuple[int, int]] = []
    for prio, _slen, s, e, raw_val, etype, desc in extractor_matches:
        if any(s < ce and cs < e for cs, ce in covered_spans):
            continue
        added = _add(raw_val, etype, desc, priority=prio)
        if added is not None:
            covered_spans.append((s, e))

    # 5) Markdown table rows: extract column-1 subject and link to specific terms in the same row
    table_row_subjects: list[tuple[str, str]] = []
    for line_match in _TABLE_LINE_RE.finditer(body_text):
        raw_row = line_match.group(1)
        low_row = raw_row.lower()
        if any(marker in low_row for marker in rules.boilerplate_contains):
            continue
        cells = [c.strip() for c in raw_row.split("|")]
        if not cells or all(set(c) <= {"-", ":", " "} for c in cells):
            continue
        first_cell = cells[0]
        if first_cell and len(first_cell.split()) <= 6:
            fc_clean = _clean_phrase(first_cell, rules)
            if (
                fc_clean
                and fc_clean.lower() not in rules.generic_table_headers
                and not _is_noise_entity(fc_clean, rules)
            ):
                subj_norm = _add(fc_clean, "CONCEPT", "Table entry", priority=2.6)
                rest_text = " ".join(c for c in cells[1:] if c)
                if subj_norm and rest_text:
                    table_row_subjects.append((subj_norm, rest_text))

    # 6) English / Latin capitalized phrases & proper nouns (reject sentence-initial plain single words!)
    if rules.enable_english_capitalized:
        for m in _CAPITALIZED_PHRASE_RE.finditer(body_text):
            ms, me = m.span(1)
            # Skip tokens strictly covered by a higher-precision extractor span (e.g. `NIST` inside `NIST 800-171A`)
            if any(cs <= ms and me <= ce for cs, ce in covered_spans):
                continue
            raw_phrase = m.group(1)
            cleaned = _clean_phrase(raw_phrase, rules)
            if not cleaned or _is_noise_entity(cleaned, rules):
                continue
            words = cleaned.split()
            if len(words) >= 2:
                if all(
                    w.lower() in rules.stop_entities or w.lower() in rules.leading_strip_words
                    for w in words
                ):
                    continue
                _add(cleaned, "CONCEPT", "Named term in document", priority=2.4)
            else:
                token = words[0]
                if _has_intrinsic_entity_shape(token, rules):
                    _add(token, "TECH", "Technical term or acronym", priority=2.6)
                elif not _is_sentence_start(body_text, m.start()):
                    if token.lower() not in rules.generic_table_headers:
                        _add(token, "CONCEPT", "Named term in document", priority=1.3)

    if not candidates:
        return KGExtractionResult(entities=[], relations=[])

    # Rank candidates by specificity + within-chunk frequency and keep top `max_entities`
    ranked_norms = sorted(
        candidates.keys(),
        key=lambda n: (
            scores[n] + 0.45 * min(4, counts.get(n, 1) - 1),
            -first_order[n],
        ),
        reverse=True,
    )[:max_entities]
    kept_set = set(ranked_norms)
    entities = [candidates[n] for n in ranked_norms]

    # Build high-precision, non-hub relations
    relations: list[RelationItem] = []
    seen_rel_keys: set[tuple[str, str, str]] = set()
    max_rels = 12

    def _add_rel(src_norm: str, rtype: str, tgt_norm: str, desc: str, weight: float) -> None:
        if len(relations) >= max_rels:
            return
        if src_norm == tgt_norm or src_norm not in kept_set or tgt_norm not in kept_set:
            return
        if rtype in ("CO_OCCURS_WITH", "MENTIONS_WITH"):
            pair = (min(src_norm, tgt_norm), rtype, max(src_norm, tgt_norm))
        else:
            pair = (src_norm, rtype, tgt_norm)
        if pair in seen_rel_keys:
            return
        seen_rel_keys.add(pair)
        relations.append(
            RelationItem(
                source=candidates[src_norm].name,
                target=candidates[tgt_norm].name,
                relation_type=rtype,
                description=desc,
                weight=weight,
            )
        )

    # 1) Typed acronym relations
    for src_n, rtype, tgt_n, desc, wt in explicit_rels:
        _add_rel(src_n, rtype, tgt_n, desc, wt)

    content_norms = [n for n in ranked_norms if n not in section_norms]
    kept_section_norms = [n for n in ranked_norms if n in section_norms]

    # 2) Same-table-row relations (row subject -> entities mentioned in that row)
    for subj_norm, rest_text in table_row_subjects:
        if subj_norm not in kept_set or len(relations) >= max_rels:
            continue
        rest_low = rest_text.lower()
        row_hits = [n for n in content_norms if n != subj_norm and _entity_in_text(n, rest_low)]
        for tgt_n in row_hits[:4]:
            _add_rel(
                subj_norm,
                "REFERENCES",
                tgt_n,
                f"Table row for '{candidates[subj_norm].name}' mentions '{candidates[tgt_n].name}'",
                0.9,
            )

    # 3) Sentence-level co-occurrence among content (non-SECTION) entities
    if len(content_norms) >= 2 and len(relations) < max_rels:
        for sent in rules.sentence_split_re.split(text):
            sent_strip = sent.strip()
            if not sent_strip or sent_strip.startswith("|") or sent_strip.startswith("#"):
                continue
            sent_low = sent_strip.lower()
            in_sent = [n for n in content_norms if _entity_in_text(n, sent_low)]
            if len(in_sent) >= 2:
                for a, b in zip(in_sent[:4], in_sent[1:4]):
                    _add_rel(
                        a,
                        "CO_OCCURS_WITH",
                        b,
                        f"Co-occurs in sentence mentioning '{candidates[a].name}' and '{candidates[b].name}'",
                        0.8,
                    )
            if len(relations) >= max_rels:
                break

    # 4) Fallback if prose/list had entities on separate lines with no sentence/table relations yet
    if not relations and len(content_norms) >= 2:
        anchor = content_norms[0]
        for other in content_norms[1:5]:
            _add_rel(
                anchor,
                "MENTIONS_WITH",
                other,
                f"Co-occurs in chunk with '{candidates[anchor].name}'",
                0.6,
            )

    # 5) Lightweight IN_SECTION edges (at most 2 top content entities -> meaningful section)
    if kept_section_norms and content_norms and len(relations) < max_rels:
        sec_norm = kept_section_norms[0]
        for ent_n in content_norms[:2]:
            _add_rel(
                ent_n,
                "IN_SECTION",
                sec_norm,
                f"Appears under section '{candidates[sec_norm].name}'",
                0.35,
            )

    return KGExtractionResult(entities=entities, relations=relations)


def _normalize_relation_type(raw: Any) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", str(raw or "RELATED_TO").upper()).strip("_") or "RELATED_TO"


def _parse_kg_json(raw_text: str, max_entities: int) -> KGExtractionResult | None:
    """Parse either compact (`e`/`r` tuple arrays) or verbose (`entities`/`relations` dicts) KG JSON."""
    match = _JSON_BLOCK_RE.search(raw_text or "")
    if not match:
        return None
    try:
        data: dict[str, Any] = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None

    if not isinstance(data, dict):
        return None

    entities_raw = data.get("e") if "e" in data else data.get("entities")
    relations_raw = data.get("r") if "r" in data else data.get("relations")
    if entities_raw is None:
        entities_raw = []
    if relations_raw is None:
        relations_raw = []
    if not isinstance(entities_raw, list):
        return None

    entity_map: dict[str, EntityItem] = {}
    for item in entities_raw:
        name = ""
        etype = "CONCEPT"
        desc = ""
        if isinstance(item, dict):
            name = " ".join(str(item.get("name") or "").split())
            etype = str(item.get("type") or "CONCEPT").strip().upper()[:32] or "CONCEPT"
            desc = " ".join(str(item.get("description") or "").split())[:240]
        elif isinstance(item, (list, tuple)) and len(item) >= 1:
            name = " ".join(str(item[0] or "").split())
            if len(item) >= 2 and item[1]:
                etype = str(item[1]).strip().upper()[:32] or "CONCEPT"
            if len(item) >= 3 and item[2]:
                desc = " ".join(str(item[2]).split())[:240]
        else:
            continue

        if len(name) < 2 or len(name) > 80:
            continue
        norm = name.lower()
        if norm not in entity_map and len(entity_map) < max_entities:
            entity_map[norm] = EntityItem(name=name, entity_type=etype, description=desc)

    relations: list[RelationItem] = []
    seen_rel_keys: set[tuple[str, str, str]] = set()
    if isinstance(relations_raw, list):
        for rel in relations_raw:
            src = ""
            tgt = ""
            rtype_raw: Any = "RELATED_TO"
            desc = ""
            if isinstance(rel, dict):
                src = " ".join(str(rel.get("source") or "").split())
                tgt = " ".join(str(rel.get("target") or "").split())
                rtype_raw = rel.get("type")
                desc = " ".join(str(rel.get("description") or "").split())[:240]
            elif isinstance(rel, (list, tuple)) and len(rel) >= 3:
                src = " ".join(str(rel[0] or "").split())
                rtype_raw = rel[1]
                tgt = " ".join(str(rel[2] or "").split())
                if len(rel) >= 4 and rel[3]:
                    desc = " ".join(str(rel[3]).split())[:240]
            else:
                continue

            if not src or not tgt or src.lower() == tgt.lower():
                continue
            src_low = src.lower()
            tgt_low = tgt.lower()
            # Ensure referenced entities exist in entity_map
            if src_low not in entity_map and len(entity_map) < max_entities + 4:
                entity_map[src_low] = EntityItem(name=src, entity_type="CONCEPT")
            if tgt_low not in entity_map and len(entity_map) < max_entities + 4:
                entity_map[tgt_low] = EntityItem(name=tgt, entity_type="CONCEPT")
            if src_low in entity_map and tgt_low in entity_map:
                rtype = _normalize_relation_type(rtype_raw)
                rkey = (src_low, rtype, tgt_low)
                if rkey in seen_rel_keys:
                    continue
                seen_rel_keys.add(rkey)
                relations.append(
                    RelationItem(
                        source=entity_map[src_low].name,
                        target=entity_map[tgt_low].name,
                        relation_type=rtype,
                        description=desc,
                        weight=1.0,
                    )
                )

    if not entity_map:
        return None
    return KGExtractionResult(entities=list(entity_map.values()), relations=relations)


def _strip_overlap_prefix(prev_text: str, curr_text: str, max_overlap: int = 400) -> str:
    """Remove duplicated overlap between consecutive chunks from the same page/sheet."""
    limit = min(len(prev_text), len(curr_text), max_overlap)
    if limit < 12:
        return curr_text
    # Search longest exact suffix of prev_text that prefixes curr_text
    for ol in range(limit, 11, -1):
        if prev_text.endswith(curr_text[:ol]):
            remainder = curr_text[ol:].lstrip("\r\n")
            return remainder if remainder else curr_text
    return curr_text


def _merge_chunk_batch_text(
    batch_chunks: list[ChunkRecord],
    chunk_overlap: int,
) -> tuple[str, str]:
    """Merge a batch of chunks into a single deduplicated prompt text and combined section title."""
    sections: list[str] = []
    parts: list[str] = []
    max_ol = max(chunk_overlap * 2, 300)

    prev_chunk: ChunkRecord | None = None
    for ch in batch_chunks:
        sec = ch.position.section_title.strip()
        if sec and sec not in sections:
            sections.append(sec)

        text = ch.content
        if (
            prev_chunk is not None
            and ch.position.page_or_sheet == prev_chunk.position.page_or_sheet
            and ch.position.char_start < prev_chunk.position.char_end
        ):
            text = _strip_overlap_prefix(prev_chunk.content, text, max_overlap=max_ol)
            if text:
                parts.append(text)
        else:
            if parts and sec and (prev_chunk is None or sec != prev_chunk.position.section_title.strip()):
                parts.append(f"\n[{sec}]\n{text}")
            else:
                parts.append(text)
        prev_chunk = ch

    combined_section = " / ".join(sections[:3]) if sections else "General"
    combined_text = "\n\n".join(p for p in parts if p)
    return combined_text, combined_section


def _attribute_batch_result(
    batch_chunks: list[ChunkRecord],
    batch_result: KGExtractionResult,
    max_entities_per_chunk: int,
    *,
    languages: Sequence[str] | None = None,
    rules_dir: Path | str | None = None,
) -> list[KGExtractionResult]:
    """Map entities and relations extracted from a multi-chunk batch back to constituent chunks."""
    if len(batch_chunks) == 1:
        return [batch_result]

    chunk_lows = [
        f"{c.position.section_title}\n{c.content}".lower()
        for c in batch_chunks
    ]
    chunk_token_sets = [
        {t.lower() for t in _TOKEN_RE.findall(txt) if len(t) >= 2}
        for txt in chunk_lows
    ]

    per_chunk_ents: list[dict[str, EntityItem]] = [{} for _ in batch_chunks]
    entity_chunk_indices: dict[str, set[int]] = {}

    for ent in batch_result.entities:
        norm = ent.normalized_name
        matched_idxs: list[int] = [
            i for i, txt in enumerate(chunk_lows) if norm and norm in txt
        ]
        if not matched_idxs:
            ent_tokens = [t.lower() for t in _TOKEN_RE.findall(norm) if len(t) >= 3]
            if ent_tokens:
                scores = [
                    sum(1 for t in ent_tokens if t in tok_set)
                    for tok_set in chunk_token_sets
                ]
                best_score = max(scores)
                if best_score > 0:
                    matched_idxs = [i for i, sc in enumerate(scores) if sc == best_score]
        if not matched_idxs:
            matched_idxs = [0]

        entity_chunk_indices[norm] = set(matched_idxs)
        for idx in matched_idxs:
            if norm not in per_chunk_ents[idx] and len(per_chunk_ents[idx]) < max_entities_per_chunk + 4:
                per_chunk_ents[idx][norm] = ent

    per_chunk_rels: list[list[RelationItem]] = [[] for _ in batch_chunks]
    for rel in batch_result.relations:
        src_norm = " ".join(rel.source.strip().lower().split())
        tgt_norm = " ".join(rel.target.strip().lower().split())
        src_idxs = entity_chunk_indices.get(src_norm, set())
        tgt_idxs = entity_chunk_indices.get(tgt_norm, set())
        both = sorted(src_idxs & tgt_idxs)
        if both:
            target_idxs = both
        elif src_idxs:
            target_idxs = [min(src_idxs)]
        elif tgt_idxs:
            target_idxs = [min(tgt_idxs)]
        else:
            target_idxs = [0]

        for idx in target_idxs:
            per_chunk_rels[idx].append(rel)

    results: list[KGExtractionResult] = []
    for i, ch in enumerate(batch_chunks):
        ents = list(per_chunk_ents[i].values())
        rels = per_chunk_rels[i]
        if not ents:
            # Ensure no chunk is left completely unlinked in the KG
            results.append(
                extract_kg_heuristic(
                    ch.content,
                    section_title=ch.position.section_title,
                    max_entities=max_entities_per_chunk,
                    languages=languages,
                    rules_dir=rules_dir,
                )
            )
        else:
            results.append(KGExtractionResult(entities=ents, relations=rels))
    return results


def _clone_kg_result(res: KGExtractionResult) -> KGExtractionResult:
    return KGExtractionResult(
        entities=[
            EntityItem(name=e.name, entity_type=e.entity_type, description=e.description)
            for e in res.entities
        ],
        relations=[
            RelationItem(
                source=r.source,
                target=r.target,
                relation_type=r.relation_type,
                description=r.description,
                weight=r.weight,
            )
            for r in res.relations
        ],
    )


class KnowledgeGraphExtractor:
    """Extracts entities and relations using MiniCPM5 (llama.cpp) with batching, compact JSON,
    smart hybrid routing, content-hash caching, and parallel workers."""

    def __init__(self, llm_client: LLMClient | None, config: IndexingConfig) -> None:
        self.llm_client = llm_client
        self.config = config
        self._llm_failed_once = False
        self._state_lock = threading.Lock()
        self._cache: dict[str, KGExtractionResult] = {}
        self._client_accepts_response_format = True
        self.last_stats = KGExtractionStats()

    def _cache_key(self, text: str, section_title: str, max_entities: int) -> str:
        normalized = " ".join(text.split())
        payload = f"{int(self.config.kg_compact_schema)}|{max_entities}|{section_title.strip().lower()}|{normalized}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _call_llm_chat(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int,
        response_format: dict[str, Any] | None,
    ) -> Any:
        assert self.llm_client is not None
        if response_format is not None and self._client_accepts_response_format:
            try:
                return self.llm_client.chat(
                    messages=messages,
                    temperature=0.0,
                    max_tokens=max_tokens,
                    response_format=response_format,
                )
            except TypeError:
                # Custom / stub LLMClient without `response_format` parameter
                with self._state_lock:
                    self._client_accepts_response_format = False
        return self.llm_client.chat(
            messages=messages,
            temperature=0.0,
            max_tokens=max_tokens,
        )

    def _extract_llm_text(
        self,
        text: str,
        section_title: str,
        max_entities: int,
        stats: KGExtractionStats | None = None,
    ) -> KGExtractionResult | None:
        with self._state_lock:
            if self._llm_failed_once:
                return None

        cache_key = ""
        if self.config.kg_cache_enabled:
            cache_key = self._cache_key(text, section_title, max_entities)
            with self._state_lock:
                cached = self._cache.get(cache_key)
            if cached is not None:
                if stats is not None:
                    with self._state_lock:
                        stats.cache_hits += 1
                return _clone_kg_result(cached)

        max_input_chars = max(2500, self.config.kg_batch_chars + 400)
        compact = self.config.kg_compact_schema
        sys_prompt = _KG_COMPACT_SYSTEM_PROMPT if compact else _KG_VERBOSE_SYSTEM_PROMPT
        max_tok = self.config.kg_max_tokens if compact else max(self.config.kg_max_tokens, 768)
        response_format: dict[str, Any] | None = None
        if self.config.kg_use_json_schema:
            response_format = _KG_COMPACT_RESPONSE_FORMAT if compact else _KG_VERBOSE_RESPONSE_FORMAT

        prompt = (
            f"Section: {section_title or 'General'}\n"
            f"Extract up to {max_entities} key entities and their relations "
            f"from this text:\n\n{text[:max_input_chars]}"
        )
        try:
            if stats is not None:
                with self._state_lock:
                    stats.llm_calls += 1
            resp = self._call_llm_chat(
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=max_tok,
                response_format=response_format,
            )
            parsed = _parse_kg_json(resp.content, max_entities=max_entities)
            if parsed is not None:
                if self.config.kg_cache_enabled and cache_key:
                    with self._state_lock:
                        self._cache[cache_key] = _clone_kg_result(parsed)
                return parsed
            logger.debug("LLM KG JSON unparseable; using heuristic fallback for chunk/batch.")
        except Exception as exc:
            logger.warning("LLM KG extraction unavailable (%s); falling back to heuristic extractor.", exc)
            with self._state_lock:
                self._llm_failed_once = True
        return None

    def _extract_heuristic(self, chunk_text: str, section_title: str = "") -> KGExtractionResult:
        return extract_kg_heuristic(
            chunk_text,
            section_title=section_title,
            max_entities=self.config.max_entities_per_chunk,
            languages=self.config.kg_languages,
            rules_dir=self.config.kg_language_rules_dir or None,
        )

    def extract(self, chunk_text: str, section_title: str = "") -> KGExtractionResult:
        """Extract KG entities & relations for a single chunk text."""
        if (
            not self.config.extract_kg_with_llm
            or self.llm_client is None
            or self._llm_failed_once
        ):
            return self._extract_heuristic(chunk_text, section_title=section_title)

        routed, _ = should_use_heuristic_routing(chunk_text, self.config)
        if routed:
            return self._extract_heuristic(chunk_text, section_title=section_title)

        parsed = self._extract_llm_text(
            text=chunk_text,
            section_title=section_title,
            max_entities=self.config.max_entities_per_chunk,
        )
        if parsed is not None:
            return parsed

        return self._extract_heuristic(chunk_text, section_title=section_title)

    def _build_llm_batches(
        self,
        llm_indexed_chunks: list[tuple[int, ChunkRecord]],
    ) -> list[list[tuple[int, ChunkRecord]]]:
        """Group consecutive LLM-eligible chunks into extraction batches up to `kg_batch_chars`."""
        if not llm_indexed_chunks:
            return []

        batch_chars = self.config.kg_batch_chars
        max_chunks = max(1, self.config.kg_batch_max_chunks)
        if batch_chars <= 0 or max_chunks <= 1:
            return [[item] for item in llm_indexed_chunks]

        batches: list[list[tuple[int, ChunkRecord]]] = []
        current: list[tuple[int, ChunkRecord]] = []
        current_chars = 0

        for item in llm_indexed_chunks:
            _, ch = item
            ch_len = len(ch.content)
            if current:
                # Account for overlap so adjacent chunks pack cleanly up to batch_chars
                prev_ch = current[-1][1]
                same_loc = ch.position.page_or_sheet == prev_ch.position.page_or_sheet
                est_added = (
                    max(0, ch_len - self.config.chunk_overlap)
                    if (same_loc and ch.position.char_start < prev_ch.position.char_end)
                    else ch_len
                )
                if len(current) >= max_chunks or (current_chars + est_added > batch_chars):
                    batches.append(current)
                    current = []
                    current_chars = 0
                    est_added = ch_len
                current.append(item)
                current_chars += est_added
            else:
                current.append(item)
                current_chars = ch_len

        if current:
            batches.append(current)
        return batches

    def extract_chunks(
        self,
        chunks: list[ChunkRecord],
        concurrency: int = 1,
    ) -> list[KGExtractionResult]:
        """Extract KG entities & relations for all chunks of a document using batching,
        smart routing, caching, and optional parallel LLM requests."""
        stats = KGExtractionStats(total_chunks=len(chunks))
        self.last_stats = stats
        if not chunks:
            return []

        results: list[KGExtractionResult | None] = [None] * len(chunks)

        if (
            not self.config.extract_kg_with_llm
            or self.llm_client is None
            or self._llm_failed_once
        ):
            stats.heuristic_routed = len(chunks)
            return [
                self._extract_heuristic(c.content, section_title=c.position.section_title)
                for c in chunks
            ]

        llm_candidates: list[tuple[int, ChunkRecord]] = []
        for idx, ch in enumerate(chunks):
            routed, _ = should_use_heuristic_routing(ch.content, self.config)
            if routed:
                stats.heuristic_routed += 1
                results[idx] = self._extract_heuristic(
                    ch.content,
                    section_title=ch.position.section_title,
                )
            else:
                llm_candidates.append((idx, ch))

        batches = self._build_llm_batches(llm_candidates)
        stats.llm_batches = len(batches)

        def _process_batch(batch: list[tuple[int, ChunkRecord]]) -> list[tuple[int, KGExtractionResult]]:
            batch_chunks = [ch for _, ch in batch]
            combined_text, combined_section = _merge_chunk_batch_text(
                batch_chunks,
                chunk_overlap=self.config.chunk_overlap,
            )
            batch_max_entities = min(
                20,
                self.config.max_entities_per_chunk + 4 * max(0, len(batch_chunks) - 1),
            )
            parsed = self._extract_llm_text(
                text=combined_text,
                section_title=combined_section,
                max_entities=batch_max_entities,
                stats=stats,
            )
            if parsed is None:
                with self._state_lock:
                    stats.fallback_chunks += len(batch_chunks)
                return [
                    (
                        orig_idx,
                        self._extract_heuristic(
                            ch.content,
                            section_title=ch.position.section_title,
                        ),
                    )
                    for orig_idx, ch in batch
                ]

            attributed = _attribute_batch_result(
                batch_chunks=batch_chunks,
                batch_result=parsed,
                max_entities_per_chunk=self.config.max_entities_per_chunk,
                languages=self.config.kg_languages,
                rules_dir=self.config.kg_language_rules_dir or None,
            )
            return [(orig_idx, res) for (orig_idx, _), res in zip(batch, attributed)]

        workers = max(1, min(concurrency, len(batches))) if batches else 1
        if workers <= 1:
            for batch in batches:
                for orig_idx, res in _process_batch(batch):
                    results[orig_idx] = res
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for batch_out in pool.map(_process_batch, batches):
                    for orig_idx, res in batch_out:
                        results[orig_idx] = res

        return [
            r
            if r is not None
            else self._extract_heuristic(
                chunks[i].content,
                section_title=chunks[i].position.section_title,
            )
            for i, r in enumerate(results)
        ]
