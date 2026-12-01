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
from typing import Any

from doc_rag.config import IndexingConfig
from doc_rag.llm.client import LLMClient
from doc_rag.models import ChunkRecord, EntityItem, KGExtractionResult, RelationItem

logger = logging.getLogger(__name__)

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)
_CAPITALIZED_PHRASE_RE = re.compile(
    r"\b([A-Z][A-Za-z0-9_-]+(?:\s+[A-Z][A-Za-z0-9_-]+){0,3})\b"
)
_BACKTICK_TERM_RE = re.compile(r"`([A-Za-z0-9_./:-]{2,50})`")
_HEADING_RE = re.compile(r"^#{1,6}\s+(.+)$", re.MULTILINE)
_TABLE_ROW_RE = re.compile(r"^\|\s*([^|\n]+?)\s*\|", re.MULTILINE)
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]+")

_STOP_ENTITIES = {
    "the",
    "this",
    "that",
    "these",
    "those",
    "how",
    "what",
    "when",
    "where",
    "who",
    "why",
    "which",
    "in",
    "on",
    "at",
    "to",
    "for",
    "of",
    "by",
    "an",
    "as",
    "and",
    "or",
    "but",
    "if",
    "is",
    "are",
    "was",
    "were",
    "be",
    "do",
    "does",
    "did",
    "has",
    "have",
    "had",
    "can",
    "will",
    "not",
    "no",
    "yes",
    "you",
    "your",
    "we",
    "our",
    "they",
    "their",
    "he",
    "she",
    "it",
    "its",
    "my",
    "all",
    "any",
    "some",
    "many",
    "most",
    "more",
    "only",
    "just",
    "even",
    "also",
    "now",
    "then",
    "here",
    "there",
    "stop",
    "use",
    "add",
    "check",
    "work",
    "start",
    "keep",
    "make",
    "let",
    "talk",
    "however",
    "instead",
    "despite",
    "since",
    "until",
    "after",
    "before",
    "below",
    "above",
    "with",
    "from",
    "into",
    "about",
    "other",
    "each",
    "every",
    "both",
    "very",
    "much",
    "well",
    "still",
    "please",
    "important",
    "example",
    "examples",
    "total",
    "legend",
    "standard",
    "annex",
    "withdrawn",
    "page",
    "sheet",
    "table",
    "section",
    "document",
    "figure",
    "note",
    "summary",
    "overview",
    "introduction",
    "conclusion",
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
}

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


def extract_kg_heuristic(
    text: str,
    section_title: str = "",
    max_entities: int = 12,
) -> KGExtractionResult:
    """Fast deterministic KG extractor used when LLM extraction is disabled, routed, or offline."""
    candidates: dict[str, EntityItem] = {}

    def _add(name: str, etype: str, desc: str = "") -> None:
        clean = " ".join(name.strip().strip("*_#:-").split())
        if len(clean) < 2 or len(clean) > 64:
            return
        norm = clean.lower()
        if norm in _STOP_ENTITIES or norm.isdigit():
            return
        if norm not in candidates and len(candidates) < max_entities:
            candidates[norm] = EntityItem(name=clean, entity_type=etype, description=desc)

    if section_title:
        _add(section_title, "SECTION", "Document section heading")

    for h in _HEADING_RE.findall(text):
        _add(h, "SECTION", "Markdown heading")

    for term in _BACKTICK_TERM_RE.findall(text):
        _add(term, "TECH", "Code or technical identifier")

    for first_cell in _TABLE_ROW_RE.findall(text):
        cell = first_cell.strip()
        if cell and not set(cell) <= {"-", ":"}:
            _add(cell, "CONCEPT", "Table entry")

    for phrase in _CAPITALIZED_PHRASE_RE.findall(text):
        _add(phrase, "CONCEPT", "Named term in document")

    entities = list(candidates.values())
    relations: list[RelationItem] = []

    # Link entities that co-occur in the same chunk (anchored by first/section entity)
    if len(entities) >= 2:
        anchor = entities[0]
        for other in entities[1 : min(len(entities), 8)]:
            relations.append(
                RelationItem(
                    source=anchor.name,
                    target=other.name,
                    relation_type="MENTIONS_WITH",
                    description=f"Co-occurs in section '{section_title or anchor.name}'",
                    weight=0.7,
                )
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

    def extract(self, chunk_text: str, section_title: str = "") -> KGExtractionResult:
        """Extract KG entities & relations for a single chunk text."""
        if (
            not self.config.extract_kg_with_llm
            or self.llm_client is None
            or self._llm_failed_once
        ):
            return extract_kg_heuristic(
                chunk_text,
                section_title=section_title,
                max_entities=self.config.max_entities_per_chunk,
            )

        routed, _ = should_use_heuristic_routing(chunk_text, self.config)
        if routed:
            return extract_kg_heuristic(
                chunk_text,
                section_title=section_title,
                max_entities=self.config.max_entities_per_chunk,
            )

        parsed = self._extract_llm_text(
            text=chunk_text,
            section_title=section_title,
            max_entities=self.config.max_entities_per_chunk,
        )
        if parsed is not None:
            return parsed

        return extract_kg_heuristic(
            chunk_text,
            section_title=section_title,
            max_entities=self.config.max_entities_per_chunk,
        )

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
                extract_kg_heuristic(
                    c.content,
                    section_title=c.position.section_title,
                    max_entities=self.config.max_entities_per_chunk,
                )
                for c in chunks
            ]

        llm_candidates: list[tuple[int, ChunkRecord]] = []
        for idx, ch in enumerate(chunks):
            routed, _ = should_use_heuristic_routing(ch.content, self.config)
            if routed:
                stats.heuristic_routed += 1
                results[idx] = extract_kg_heuristic(
                    ch.content,
                    section_title=ch.position.section_title,
                    max_entities=self.config.max_entities_per_chunk,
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
                        extract_kg_heuristic(
                            ch.content,
                            section_title=ch.position.section_title,
                            max_entities=self.config.max_entities_per_chunk,
                        ),
                    )
                    for orig_idx, ch in batch
                ]

            attributed = _attribute_batch_result(
                batch_chunks=batch_chunks,
                batch_result=parsed,
                max_entities_per_chunk=self.config.max_entities_per_chunk,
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
            else extract_kg_heuristic(
                chunks[i].content,
                section_title=chunks[i].position.section_title,
                max_entities=self.config.max_entities_per_chunk,
            )
            for i, r in enumerate(results)
        ]
