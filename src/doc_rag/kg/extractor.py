"""Knowledge Graph entity and relation extractor (MiniCPM5 via llama.cpp + heuristic fallback)."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from doc_rag.config import IndexingConfig
from doc_rag.llm.client import LLMClient
from doc_rag.models import EntityItem, KGExtractionResult, RelationItem

logger = logging.getLogger(__name__)

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)
_CAPITALIZED_PHRASE_RE = re.compile(
    r"\b([A-Z][A-Za-z0-9_-]+(?:\s+[A-Z][A-Za-z0-9_-]+){0,3})\b"
)
_BACKTICK_TERM_RE = re.compile(r"`([A-Za-z0-9_./:-]{2,50})`")
_HEADING_RE = re.compile(r"^#{1,6}\s+(.+)$", re.MULTILINE)
_TABLE_ROW_RE = re.compile(r"^\|\s*([^|\n]+?)\s*\|", re.MULTILINE)

_STOP_ENTITIES = {
    "the",
    "this",
    "that",
    "these",
    "those",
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

_KG_SYSTEM_PROMPT = (
    "You extract a compact Knowledge Graph from a document chunk. "
    "Respond with STRICT JSON only — no markdown fences, no commentary. "
    'Schema: {"entities": [{"name": "...", "type": "PERSON|ORG|PRODUCT|TECH|METRIC|LOCATION|CONCEPT", '
    '"description": "..."}], '
    '"relations": [{"source": "...", "target": "...", "type": "UPPER_SNAKE_RELATION", "description": "..."}]}. '
    "Keep entity names canonical and concise. Only include facts explicitly stated in the text."
)


def extract_kg_heuristic(
    text: str,
    section_title: str = "",
    max_entities: int = 12,
) -> KGExtractionResult:
    """Fast deterministic KG extractor used when LLM extraction is disabled or offline."""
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


def _parse_kg_json(raw_text: str, max_entities: int) -> KGExtractionResult | None:
    match = _JSON_BLOCK_RE.search(raw_text or "")
    if not match:
        return None
    try:
        data: dict[str, Any] = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None

    entities_raw = data.get("entities") or []
    relations_raw = data.get("relations") or []
    if not isinstance(entities_raw, list):
        return None

    entity_map: dict[str, EntityItem] = {}
    for item in entities_raw:
        if not isinstance(item, dict):
            continue
        name = " ".join(str(item.get("name") or "").split())
        if len(name) < 2 or len(name) > 80:
            continue
        norm = name.lower()
        if norm not in entity_map and len(entity_map) < max_entities:
            etype = str(item.get("type") or "CONCEPT").strip().upper()[:32] or "CONCEPT"
            desc = " ".join(str(item.get("description") or "").split())[:240]
            entity_map[norm] = EntityItem(name=name, entity_type=etype, description=desc)

    relations: list[RelationItem] = []
    if isinstance(relations_raw, list):
        for rel in relations_raw:
            if not isinstance(rel, dict):
                continue
            src = " ".join(str(rel.get("source") or "").split())
            tgt = " ".join(str(rel.get("target") or "").split())
            if not src or not tgt or src.lower() == tgt.lower():
                continue
            # Ensure referenced entities exist in entity_map
            if src.lower() not in entity_map and len(entity_map) < max_entities + 4:
                entity_map[src.lower()] = EntityItem(name=src, entity_type="CONCEPT")
            if tgt.lower() not in entity_map and len(entity_map) < max_entities + 4:
                entity_map[tgt.lower()] = EntityItem(name=tgt, entity_type="CONCEPT")
            if src.lower() in entity_map and tgt.lower() in entity_map:
                rtype = (
                    re.sub(r"[^A-Za-z0-9_]+", "_", str(rel.get("type") or "RELATED_TO").upper()).strip("_")
                    or "RELATED_TO"
                )
                desc = " ".join(str(rel.get("description") or "").split())[:240]
                relations.append(
                    RelationItem(
                        source=entity_map[src.lower()].name,
                        target=entity_map[tgt.lower()].name,
                        relation_type=rtype,
                        description=desc,
                        weight=1.0,
                    )
                )

    if not entity_map:
        return None
    return KGExtractionResult(entities=list(entity_map.values()), relations=relations)


class KnowledgeGraphExtractor:
    """Extracts entities and relations using MiniCPM5 (llama.cpp) with graceful heuristic fallback."""

    def __init__(self, llm_client: LLMClient | None, config: IndexingConfig) -> None:
        self.llm_client = llm_client
        self.config = config
        self._llm_failed_once = False

    def extract(self, chunk_text: str, section_title: str = "") -> KGExtractionResult:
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

        prompt = (
            f"Section: {section_title or 'General'}\n"
            f"Extract up to {self.config.max_entities_per_chunk} key entities and their relations "
            f"from this text:\n\n{chunk_text[:2500]}"
        )
        try:
            resp = self.llm_client.chat(
                messages=[
                    {"role": "system", "content": _KG_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                max_tokens=768,
            )
            parsed = _parse_kg_json(resp.content, max_entities=self.config.max_entities_per_chunk)
            if parsed is not None:
                return parsed
            logger.debug("LLM KG JSON unparseable; using heuristic fallback for chunk.")
        except Exception as exc:
            logger.warning("LLM KG extraction unavailable (%s); falling back to heuristic extractor.", exc)
            self._llm_failed_once = True

        return extract_kg_heuristic(
            chunk_text,
            section_title=section_title,
            max_entities=self.config.max_entities_per_chunk,
        )
