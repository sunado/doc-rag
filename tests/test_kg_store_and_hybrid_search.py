"""Tests for sqlite-vec Knowledge Graph store, hybrid search with exact positions, and MCP tools."""

from __future__ import annotations

from pathlib import Path

from doc_rag.config import AppConfig
from doc_rag.kg import KnowledgeGraphStore, chunk_markdown_document, extract_kg_heuristic
from doc_rag.llm import EmbeddingClient
from doc_rag.mcp_server import create_mcp_server
from doc_rag.search import HybridSearchEngine


def test_sqlite_vec_kg_hybrid_search_returns_file_and_position(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.paths.db_path = tmp_path / "kg.db"
    cfg.embedding.provider = "hash"
    cfg.embedding.dimension = 128

    src_file = tmp_path / "architecture.md"
    markdown = (
        '<!-- doc_rag:loc label="Page 1" -->\n'
        "# Architecture\n\n"
        "MiniCPM5 uses 4-bit GGUF quantization on llama.cpp for local inference.\n\n"
        '<!-- doc_rag:loc label="Page 2" -->\n'
        "## Storage Engine\n\n"
        "The Knowledge Graph is persisted inside sqlite-vec with FTS5 hybrid ranking.\n"
        "PaddleOCR parses embedded tables into Markdown tables via tool calls.\n"
    )
    src_file.write_text(markdown, encoding="utf-8")

    chunks = chunk_markdown_document(markdown, source_path=src_file, chunk_size=300, chunk_overlap=40)
    assert len(chunks) >= 2

    emb = EmbeddingClient(cfg.embedding)
    chunk_vecs = emb.embed_texts([c.content for c in chunks])
    chunk_ents = []
    chunk_rels = []
    unique_ents = {}
    for c in chunks:
        kg = extract_kg_heuristic(c.content, section_title=c.position.section_title)
        chunk_ents.append(kg.entities)
        chunk_rels.append(kg.relations)
        for e in kg.entities:
            unique_ents.setdefault(e.normalized_name, e)
    ent_keys = list(unique_ents.keys())
    ent_vecs = dict(zip(ent_keys, emb.embed_texts([unique_ents[k].name for k in ent_keys])))

    with KnowledgeGraphStore(cfg.paths.db_path, embedding_dim=128) as store:
        store.upsert_document(
            file_path=str(src_file.resolve()),
            file_name=src_file.name,
            file_ext=".md",
            file_hash="abc123",
            file_size=len(markdown),
            mtime=1.0,
            temp_md_path=str(tmp_path / "temp.md"),
            chunks=chunks,
            chunk_embeddings=chunk_vecs,
            chunk_entities=chunk_ents,
            chunk_relations=chunk_rels,
            entity_embeddings=ent_vecs,
        )

        stats = store.get_stats()
        assert stats["documents"] == 1
        assert stats["chunks"] == len(chunks)
        assert stats["entities"] > 0

        engine = HybridSearchEngine(store=store, embedding_client=emb, llm_client=None, config=cfg.search)
        res = engine.search("How does sqlite-vec store the Knowledge Graph and PaddleOCR tables?", top_k=3, synthesize_answer=False)

        assert len(res.hits) >= 1
        top_hit = res.hits[0]
        assert top_hit.file_path == str(src_file.resolve())
        assert top_hit.page_or_sheet == "Page 2"
        assert top_hit.section_title == "Storage Engine"
        assert top_hit.start_line >= 1
        assert top_hit.end_line >= top_hit.start_line
        assert "Page 2" in top_hit.position_label
        assert "Lines" in top_hit.position_label

    # Verify MCP server registration & tool schema
    mcp = create_mcp_server(cfg)
    assert mcp.name == "doc-rag"
    emb.close()
