"""Core data models for documents, chunks, positions, Knowledge Graph, and search results."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class ExtractedImage:
    """An image extracted from a document (or rendered from a scanned PDF page)."""

    image_id: str
    image_path: Path
    source_file: Path
    location_label: str  # e.g. "page 3", "sheet 'Sales'", "paragraph 12"
    caption: str = ""
    placeholder_token: str = ""


@dataclass(slots=True)
class ConvertedDocument:
    """Result of converting a raw document into `.temp/` Markdown + extracted images."""

    source_path: Path
    file_hash: str
    file_size: int
    mtime: float
    temp_md_path: Path
    markdown: str
    images: list[ExtractedImage] = field(default_factory=list)
    ocr_tool_calls_used: int = 0
    ocr_fallback_used: int = 0


@dataclass(slots=True)
class SourcePosition:
    """Exact location of a chunk inside its original file and converted Markdown."""

    file_path: str
    file_name: str
    page_or_sheet: str = ""  # e.g. "Page 2", "Sheet 'Q1'", "Document"
    section_title: str = ""
    start_line: int = 1
    end_line: int = 1
    char_start: int = 0
    char_end: int = 0

    @property
    def label(self) -> str:
        parts: list[str] = []
        if self.page_or_sheet:
            parts.append(self.page_or_sheet)
        if self.section_title:
            parts.append(f"Section '{self.section_title}'")
        parts.append(f"Lines {self.start_line}-{self.end_line}")
        parts.append(f"Chars {self.char_start}-{self.char_end}")
        return ", ".join(parts)


@dataclass(slots=True)
class ChunkRecord:
    """A text chunk ready for embedding and Knowledge Graph indexing."""

    chunk_index: int
    content: str
    position: SourcePosition
    chunk_id: int | None = None
    doc_id: int | None = None


@dataclass(slots=True)
class EntityItem:
    """A Knowledge Graph node extracted from chunks."""

    name: str
    entity_type: str = "CONCEPT"
    description: str = ""

    @property
    def normalized_name(self) -> str:
        return " ".join(self.name.strip().lower().split())


@dataclass(slots=True)
class RelationItem:
    """A directed Knowledge Graph edge connecting two entities."""

    source: str
    target: str
    relation_type: str = "RELATED_TO"
    description: str = ""
    weight: float = 1.0


@dataclass(slots=True)
class KGExtractionResult:
    entities: list[EntityItem] = field(default_factory=list)
    relations: list[RelationItem] = field(default_factory=list)


def compact_position_label(
    *,
    page_or_sheet: str | None,
    section_title: str | None,
    file_name: str | None,
    start_line: int | None,
    end_line: int | None,
    fallback: str = "",
) -> str:
    """Short location string without byte-offset noise (e.g. `Page 29, L610-653`)."""
    parts: list[str] = []
    loc = (page_or_sheet or "").strip()
    if loc and loc.lower() != "document":
        parts.append(loc)
    sec = (section_title or "").strip()
    sec_low = sec.lower()
    if (
        sec
        and sec_low != loc.lower()
        and sec_low != (file_name or "").strip().lower()
        and not sec_low.startswith("page ")
        and not sec_low.startswith("ocr content (")
    ):
        parts.append(sec[:48])
    start = int(start_line or 0)
    end = int(end_line or 0)
    if start > 0:
        parts.append(f"L{start}" if end <= start else f"L{start}-{end}")
    return ", ".join(parts) if parts else fallback


@dataclass(slots=True)
class SearchHit:
    """A ranked evidence chunk returned by hybrid search."""

    chunk_id: int
    doc_id: int
    file_path: str
    file_name: str
    page_or_sheet: str
    section_title: str
    start_line: int
    end_line: int
    char_start: int
    char_end: int
    position_label: str
    content: str
    score: float
    vector_rank: int | None = None
    fts_rank: int | None = None
    graph_rank: int | None = None
    matched_entities: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "file_path": self.file_path,
            "file_name": self.file_name,
            "position": {
                "label": self.position_label,
                "page_or_sheet": self.page_or_sheet,
                "section_title": self.section_title,
                "start_line": self.start_line,
                "end_line": self.end_line,
                "char_start": self.char_start,
                "char_end": self.char_end,
            },
            "score": round(self.score, 6),
            "signals": {
                "vector_rank": self.vector_rank,
                "fts_rank": self.fts_rank,
                "graph_rank": self.graph_rank,
                "matched_entities": self.matched_entities,
            },
            "content": self.content,
        }

    def readable_location(self) -> str:
        """Human-readable location without code line-range syntax (e.g. `Page 29`, `Sheet 'Roadmap'`)."""
        parts: list[str] = []
        loc = (self.page_or_sheet or "").strip()
        if loc and loc.lower() != "document":
            parts.append(loc)
        sec = (self.section_title or "").strip()
        sec_low = sec.lower()
        if (
            sec
            and sec_low != loc.lower()
            and sec_low != (self.file_name or "").strip().lower()
            and not sec_low.startswith("page ")
            and not sec_low.startswith("ocr content (")
        ):
            parts.append(sec[:48])
        return " · ".join(parts) if parts else "Document"

    def compact_position(self) -> str:
        """Short location string without byte-offset noise (e.g. `Page 29, L610-653`)."""
        return compact_position_label(
            page_or_sheet=self.page_or_sheet,
            section_title=self.section_title,
            file_name=self.file_name,
            start_line=self.start_line,
            end_line=self.end_line,
            fallback=self.position_label,
        )

    def to_compact_dict(
        self,
        *,
        snippet: str | None = None,
        max_snippet_chars: int = 380,
        include_content: bool = False,
        file_ref: str | None = None,
    ) -> dict[str, Any]:
        """Return a token-efficient flat representation with a query-focused snippet (or full content)."""
        item: dict[str, Any] = {"chunk_id": self.chunk_id}
        if file_ref is not None:
            item["file"] = file_ref
        else:
            item["file_name"] = self.file_name
            item["file_path"] = self.file_path
        item["pos"] = self.compact_position()
        item["score"] = round(self.score, 6)
        if include_content:
            item["content"] = self.content
            return item

        raw_clean = self.content.strip()
        snip = (snippet if snippet is not None else raw_clean[:max_snippet_chars]).strip()
        item["snippet"] = snip
        if len(snip) < len(raw_clean):
            item["truncated"] = True
        return item


@dataclass(slots=True)
class HybridSearchResponse:
    query: str
    answer: str
    hits: list[SearchHit] = field(default_factory=list)
    graph_context: list[dict[str, Any]] = field(default_factory=list)
    synthesized: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "answer": self.answer,
            "sources": [h.to_dict() for h in self.hits],
            "graph_context": self.graph_context,
        }

    def to_compact_dict(
        self,
        *,
        snippet_chars: int = 380,
        top_snippet_chars: int | None = None,
        max_total_chars: int = 2600,
        citation_preview_chars: int = 160,
        include_full_content: bool = False,
        max_graph_triples: int = 6,
    ) -> dict[str, Any]:
        """Return a token-lean payload designed for MCP / AI assistants.

        - Deduplicates repeated file paths into a top-level `files` map (`f1`, `f2`, ...).
        - Without LLM synthesis (`synthesized=False`): uses an adaptive rank-weighted character
          budget (`top_snippet_chars` for top 1-2 hits, `snippet_chars` for supporting hits, bounded
          by `max_total_chars`) so the primary answer arrives complete in 1 shot without forcing a
          follow-up `get_chunk_context` call.
        - With LLM synthesis (`synthesized=True`): returns the synthesized `answer` plus short
          citation previews (`citation_preview_chars`) instead of duplicating full chunks.
        """
        from doc_rag.search.snippet import extract_query_snippet

        files_map: dict[str, str] = {}
        path_to_ref: dict[str, str] = {}
        for hit in self.hits:
            if hit.file_path not in path_to_ref:
                ref = f"f{len(files_map) + 1}"
                path_to_ref[hit.file_path] = ref
                files_map[ref] = hit.file_path

        sources: list[dict[str, Any]] = []
        used_chars = 0
        total_budget = max(snippet_chars, int(max_total_chars))
        n_hits = len(self.hits)
        eff_top_cap = max(snippet_chars, int(top_snippet_chars)) if top_snippet_chars is not None else snippet_chars

        for idx, hit in enumerate(self.hits):
            fref = path_to_ref[hit.file_path]
            if include_full_content:
                sources.append(hit.to_compact_dict(include_content=True, file_ref=fref))
                continue

            if self.synthesized:
                slot_budget = citation_preview_chars
                snip = extract_query_snippet(hit.content, self.query, max_chars=slot_budget)
            else:
                remaining_hits = n_hits - idx - 1
                reserve_for_tail = remaining_hits * min(220, snippet_chars)
                avail = max(160, total_budget - used_chars - reserve_for_tail)
                if idx < 2 and top_snippet_chars is not None:
                    slot_budget = min(eff_top_cap, avail)
                else:
                    slot_budget = min(snippet_chars, max(160, total_budget - used_chars))
                # Avoid pointless near-miss truncation that would trigger a follow-up read
                raw_clean = hit.content.strip()
                near_miss_margin = 120 if top_snippet_chars is not None else 0
                if len(raw_clean) <= slot_budget + near_miss_margin and (used_chars + len(raw_clean) <= total_budget + near_miss_margin):
                    snip = raw_clean
                else:
                    snip = extract_query_snippet(hit.content, self.query, max_chars=slot_budget)
                used_chars += len(snip)

            sources.append(
                hit.to_compact_dict(
                    snippet=snip,
                    max_snippet_chars=slot_budget,
                    include_content=False,
                    file_ref=fref,
                )
            )

        compact_triples: list[str] = []
        seen_triples: set[tuple[str, str, str]] = set()
        for t in self.graph_context:
            src = str(t.get("source", "")).strip()
            rel = str(t.get("relation", "")).strip()
            tgt = str(t.get("target", "")).strip()
            if not (src and rel and tgt):
                continue
            key = (src.lower(), rel.upper(), tgt.lower())
            if key in seen_triples:
                continue
            seen_triples.add(key)
            compact_triples.append(f"{src} --[{rel}]--> {tgt}")
            if len(compact_triples) >= max(0, max_graph_triples):
                break

        out: dict[str, Any] = {"query": self.query}
        if self.synthesized:
            out["answer"] = self.answer
            out["synthesized"] = True
        elif not self.hits and self.answer:
            out["answer"] = self.answer
        if files_map:
            out["files"] = files_map
        out["sources"] = sources
        if compact_triples:
            out["graph_context"] = compact_triples
        if not include_full_content and any(s.get("truncated") for s in sources):
            out["hint"] = "Only call get_chunk_context(chunk_id) if a truncated source is missing needed detail."
        return out

    def to_markdown(
        self,
        *,
        snippet_chars: int = 380,
        top_snippet_chars: int | None = 1150,
        max_total_chars: int = 2600,
        citation_preview_chars: int = 160,
        include_full_content: bool = False,
        max_graph_triples: int = 6,
    ) -> str:
        """Format search results as clean, ready-to-cite Markdown (similar to web search results).

        Avoids JSON boilerplate, `snippet`/`truncated` flags, code-style line ranges, and follow-up
        tool hints that cause coding-agent harnesses (such as VS Code Copilot) to trigger unnecessary
        secondary `read_file` or `get_chunk_context` tool calls.
        """
        from doc_rag.search.snippet import extract_query_snippet

        if not self.hits:
            return self.answer or "No relevant indexed documents were found for your query."

        total_budget = max(snippet_chars, int(max_total_chars))
        n_hits = len(self.hits)
        eff_top_cap = max(snippet_chars, int(top_snippet_chars)) if top_snippet_chars is not None else snippet_chars

        passages: list[tuple[SearchHit, str]] = []
        used_chars = 0
        for idx, hit in enumerate(self.hits):
            if include_full_content:
                text = hit.content.strip()
            elif self.synthesized:
                text = extract_query_snippet(hit.content, self.query, max_chars=citation_preview_chars)
            else:
                remaining_hits = n_hits - idx - 1
                reserve_for_tail = remaining_hits * min(220, snippet_chars)
                avail = max(160, total_budget - used_chars - reserve_for_tail)
                if idx < 2 and top_snippet_chars is not None:
                    slot_budget = min(eff_top_cap, avail)
                else:
                    slot_budget = min(snippet_chars, max(160, total_budget - used_chars))
                raw_clean = hit.content.strip()
                near_miss_margin = 120 if top_snippet_chars is not None else 0
                if (
                    len(raw_clean) <= slot_budget + near_miss_margin
                    and used_chars + len(raw_clean) <= total_budget + near_miss_margin
                ):
                    text = raw_clean
                else:
                    text = extract_query_snippet(hit.content, self.query, max_chars=slot_budget)
                used_chars += len(text)

            # Strip redundant leading `## Page N` heading when location already names that page
            loc = hit.readable_location()
            lines = text.splitlines()
            if lines and lines[0].lstrip("#").strip().lower() == (hit.page_or_sheet or "").strip().lower():
                text = "\n".join(lines[1:]).strip()
            passages.append((hit, text))

        blocks: list[str] = []
        if self.synthesized:
            blocks.append(self.answer.strip())
            cite_lines = ["### Citations"]
            for idx, (hit, preview) in enumerate(passages, start=1):
                one_line = " ".join(preview.split())
                cite_lines.append(f"- [{idx}] {hit.file_name} ({hit.readable_location()}, chunk {hit.chunk_id}): {one_line}")
            blocks.append("\n".join(cite_lines))
        else:
            for idx, (hit, text) in enumerate(passages, start=1):
                loc = hit.readable_location()
                blocks.append(f"### [{idx}] {hit.file_name} — {loc} (chunk {hit.chunk_id})\n{text}")

        compact_triples: list[str] = []
        seen_triples: set[tuple[str, str, str]] = set()
        for t in self.graph_context:
            src = str(t.get("source", "")).strip()
            rel = str(t.get("relation", "")).strip()
            tgt = str(t.get("target", "")).strip()
            if not (src and rel and tgt):
                continue
            key = (src.lower(), rel.upper(), tgt.lower())
            if key in seen_triples:
                continue
            seen_triples.add(key)
            compact_triples.append(f"- {src} --[{rel}]--> {tgt}")
            if len(compact_triples) >= max(0, max_graph_triples):
                break
        if compact_triples:
            blocks.append("### Knowledge Graph Facts\n" + "\n".join(compact_triples))

        # Deduplicated source paths footer
        seen_paths: dict[str, str] = {}
        for hit, _ in passages:
            seen_paths.setdefault(hit.file_path, hit.file_name)
        src_lines = ["Sources:"] + [f"- {name}: {path}" for path, name in seen_paths.items()]
        blocks.append("\n".join(src_lines))

        return "\n\n".join(blocks)


@dataclass(slots=True)
class IndexSummary:
    folder: str
    total_discovered: int = 0
    indexed: int = 0
    updated: int = 0
    skipped: int = 0
    deleted: int = 0
    failed: list[dict[str, str]] = field(default_factory=list)
    total_chunks: int = 0
    total_entities: int = 0
    total_relations: int = 0
    ocr_tool_calls: int = 0
    ocr_fallbacks: int = 0


@dataclass(slots=True)
class LinkSummary:
    """Summary returned by Stage-2 Knowledge Graph linking (`doc-rag link`)."""

    db_path: str
    backend: str
    model: str
    device: str
    documents_total: int = 0
    documents_linked: int = 0
    documents_skipped: int = 0
    chunks_processed: int = 0
    entities_before: int = 0
    entities_after: int = 0
    relations_before: int = 0
    relations_after: int = 0
    relation_types: dict[str, int] = field(default_factory=dict)
    elapsed_seconds: float = 0.0
    failed: list[dict[str, str]] = field(default_factory=list)
