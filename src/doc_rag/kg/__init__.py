"""Knowledge Graph chunking, extraction, and sqlite-vec storage."""

from doc_rag.kg.chunker import chunk_markdown_document
from doc_rag.kg.extractor import (
    KGExtractionStats,
    KnowledgeGraphExtractor,
    extract_kg_heuristic,
    should_use_heuristic_routing,
)
from doc_rag.kg.languages import (
    LanguageRuleSet,
    MergedLanguageRules,
    get_merged_language_rules,
    list_available_languages,
    load_language_rule,
    resolve_language_rules_for_text,
)
from doc_rag.kg.store import KnowledgeGraphStore

__all__ = [
    "KGExtractionStats",
    "KnowledgeGraphExtractor",
    "KnowledgeGraphStore",
    "LanguageRuleSet",
    "MergedLanguageRules",
    "chunk_markdown_document",
    "extract_kg_heuristic",
    "get_merged_language_rules",
    "list_available_languages",
    "load_language_rule",
    "resolve_language_rules_for_text",
    "should_use_heuristic_routing",
]
