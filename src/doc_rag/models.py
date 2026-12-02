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


@dataclass(slots=True)
class HybridSearchResponse:
    query: str
    answer: str
    hits: list[SearchHit] = field(default_factory=list)
    graph_context: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "answer": self.answer,
            "sources": [h.to_dict() for h in self.hits],
            "graph_context": self.graph_context,
        }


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
