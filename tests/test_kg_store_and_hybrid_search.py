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


def test_default_retrieval_uses_vector_plus_fts_and_skips_kg(tmp_path: Path) -> None:
    cfg = AppConfig()
    assert cfg.search.vector_weight == 0.67
    assert cfg.search.fts_weight == 0.33
    assert cfg.search.graph_weight == 0.0

    cfg.paths.db_path = tmp_path / "kg.db"
    cfg.embedding.provider = "hash"
    cfg.embedding.dimension = 128

    src_file = tmp_path / "guide.md"
    markdown = "# Guide\n\nVector plus FTS5 hybrid retrieval avoids unnecessary KG scans.\n"
    src_file.write_text(markdown, encoding="utf-8")
    chunks = chunk_markdown_document(markdown, source_path=src_file, chunk_size=300, chunk_overlap=40)
    emb = EmbeddingClient(cfg.embedding)
    chunk_vecs = emb.embed_texts([c.content for c in chunks])

    with KnowledgeGraphStore(cfg.paths.db_path, embedding_dim=128) as store:
        store.upsert_document(
            file_path=str(src_file.resolve()),
            file_name=src_file.name,
            file_ext=".md",
            file_hash="def456",
            file_size=len(markdown),
            mtime=1.0,
            temp_md_path=str(tmp_path / "guide.md"),
            chunks=chunks,
            chunk_embeddings=chunk_vecs,
            chunk_entities=[[] for _ in chunks],
            chunk_relations=[[] for _ in chunks],
            entity_embeddings={},
        )

        # Fail immediately if KG lookup methods are invoked under default graph_weight=0.0
        def _boom(*args, **kwargs):
            raise AssertionError("KG retrieval should be skipped when graph_weight == 0.0")

        store.search_entities_by_text = _boom  # type: ignore[method-assign]
        store.search_vector_entities = _boom  # type: ignore[method-assign]
        store.expand_graph = _boom  # type: ignore[method-assign]

        engine = HybridSearchEngine(store=store, embedding_client=emb, llm_client=None, config=cfg.search)
        hits, triples = engine.retrieve("Vector plus FTS5 hybrid retrieval", top_k=3)
        assert len(hits) == 1
        assert hits[0].vector_rank == 1
        assert hits[0].fts_rank == 1
        assert hits[0].graph_rank is None
        assert triples == []
    emb.close()


def test_fts_stopwords_and_fts_entities_backfill_and_cleanup(tmp_path: Path) -> None:
    from doc_rag.kg.store import _safe_fts_query
    from doc_rag.models import EntityItem

    # Stopwords stripped, informative tokens kept, CJK preserved, stopword-only fallback safe
    assert _safe_fts_query("What are the challenges in estimating output impedance?") == (
        '"challenges" OR "estimating" OR "output" OR "impedance"'
    )
    assert _safe_fts_query("to be or not to be") == '"to" OR "be" OR "or" OR "not"'
    assert '"向量"' in _safe_fts_query("the 向量 search")

    db_path = tmp_path / "legacy_kg.db"
    src_file = tmp_path / "grid.md"
    markdown = "# Grid Impedance\n\nOutput impedance estimation in inverter grids uses Kalman Filter.\n"
    src_file.write_text(markdown, encoding="utf-8")
    chunks = chunk_markdown_document(markdown, source_path=src_file, chunk_size=300, chunk_overlap=40)
    cfg = AppConfig()
    cfg.embedding.provider = "hash"
    cfg.embedding.dimension = 64
    emb = EmbeddingClient(cfg.embedding)
    vecs = emb.embed_texts([c.content for c in chunks])
    ents = [EntityItem(name="Kalman Filter", entity_type="METHOD", description="Recursive state estimator")]

    with KnowledgeGraphStore(db_path, embedding_dim=64) as store:
        store.upsert_document(
            file_path=str(src_file.resolve()),
            file_name=src_file.name,
            file_ext=".md",
            file_hash="hash1",
            file_size=len(markdown),
            mtime=1.0,
            temp_md_path=str(tmp_path / "grid.md"),
            chunks=chunks,
            chunk_embeddings=vecs,
            chunk_entities=[ents for _ in chunks],
            chunk_relations=[[] for _ in chunks],
            entity_embeddings={ents[0].normalized_name: vecs[0]},
        )
        assert store.search_entities_by_text("How does Kalman Filter work?", limit=5)
        # Simulate opening a pre-upgrade DB that had entities but an empty/missing fts_entities table
        with store.conn:
            store.conn.execute("DROP TABLE fts_entities")

    # Re-opening automatically recreates & backfills fts_entities with zero re-indexing
    with KnowledgeGraphStore(db_path, embedding_dim=64) as store:
        fts_cnt = store.conn.execute("SELECT COUNT(*) FROM fts_entities").fetchone()[0]
        assert fts_cnt == 1
        eids = store.search_entities_by_text("Kalman Filter", limit=5)
        assert len(eids) == 1

        # Deleting the document prunes orphan entities from both entities and fts_entities
        assert store.delete_document_by_path(str(src_file.resolve())) is True
        assert store.conn.execute("SELECT COUNT(*) FROM entities").fetchone()[0] == 0
        assert store.conn.execute("SELECT COUNT(*) FROM fts_entities").fetchone()[0] == 0
    emb.close()
