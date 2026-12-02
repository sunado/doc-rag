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


def test_heuristic_kg_filters_structural_and_sentence_start_noise_and_extracts_rich_relations() -> None:
    text = (
        "# 2401.03305v2.pdf\n"
        "## Page 1\n"
        "Thus, we evaluate Retrieval-Augmented Generation (RAG) with sqlite-vec and llama.cpp.\n"
        "Furthermore, Theorem 1 shows that Netflix improved Security Health using NIST 800-171A.\n"
        "Finally, Table 1 (Page 1) summarizes the results.\n\n"
        "## Sheet 'Example Strategic Roadmap'\n"
        "| Compliance & Audit | Frameworks: SOC 2, ISO 27001, CMMC |\n"
    )
    res = extract_kg_heuristic(text, section_title="Page 1", max_entities=15)
    names_low = {e.normalized_name for e in res.entities}

    # Structural & sentence-initial noise must be dropped
    for banned in ("page 1", "2401.03305v2.pdf", "thus", "furthermore", "finally", "theorem 1", "table 1 (page 1)"):
        assert banned not in names_low, f"Noise entity should be filtered: {banned}"

    # High-signal domain entities should be extracted & normalized
    assert "rag" in names_low
    assert "retrieval-augmented generation" in names_low
    assert "sqlite-vec" in names_low
    assert "llama.cpp" in names_low
    assert "netflix" in names_low
    assert "security health" in names_low
    assert "nist 800-171a" in names_low
    assert "compliance & audit" in names_low
    assert "iso 27001" in names_low
    assert "example strategic roadmap" in names_low  # unwrapped from Sheet '...'

    # Typed acronym and table-row relations should be emitted (not Page 1 star links)
    rel_triples = {(r.source.lower(), r.relation_type, r.target.lower()) for r in res.relations}
    assert ("rag", "ABBREVIATION_OF", "retrieval-augmented generation") in rel_triples
    assert ("compliance & audit", "REFERENCES", "iso 27001") in rel_triples
    assert all(r.source.lower() != "page 1" and r.target.lower() != "page 1" for r in res.relations)


def test_expand_graph_idf_damping_and_hub_suppression(tmp_path: Path) -> None:
    from doc_rag.models import ChunkRecord, EntityItem, RelationItem, SourcePosition

    db_path = tmp_path / "hub_test.db"
    cfg = AppConfig()
    cfg.embedding.provider = "hash"
    cfg.embedding.dimension = 32
    emb = EmbeddingClient(cfg.embedding)

    # Create 60 chunks across a document:
    # - `MegaHub` appears in 50 chunks (should be capped as a mega-hub)
    # - `Kalman Filter` and `Output Impedance` appear together in only 2 specific chunks
    chunks: list[ChunkRecord] = []
    chunk_ents: list[list[EntityItem]] = []
    chunk_rels: list[list[RelationItem]] = []
    hub_ent = EntityItem(name="MegaHub", entity_type="CONCEPT")
    rare_a = EntityItem(name="Kalman Filter", entity_type="TECH")
    rare_b = EntityItem(name="Output Impedance", entity_type="CONCEPT")

    for i in range(60):
        content = f"Chunk {i} discussing grid systems."
        if i in (10, 11):
            content = f"Chunk {i} uses Kalman Filter to estimate Output Impedance."
        chunks.append(
            ChunkRecord(
                chunk_index=i,
                content=content,
                position=SourcePosition(
                    file_path=str(tmp_path / "doc.md"),
                    file_name="doc.md",
                    page_or_sheet=f"Page {i + 1}",
                    section_title="Body",
                    start_line=i + 1,
                    end_line=i + 1,
                    char_start=i * 40,
                    char_end=i * 40 + len(content),
                ),
            )
        )
        ents: list[EntityItem] = []
        rels: list[RelationItem] = []
        if i < 50:
            ents.append(hub_ent)
        if i in (10, 11):
            ents.extend([rare_a, rare_b])
            rels.append(RelationItem(source="Kalman Filter", target="Output Impedance", relation_type="CO_OCCURS_WITH", weight=0.8))
            rels.append(RelationItem(source="Kalman Filter", target="MegaHub", relation_type="MENTIONS_WITH", weight=0.7))
        chunk_ents.append(ents)
        chunk_rels.append(rels)

    vecs = emb.embed_texts([c.content for c in chunks])
    ent_vecs = {
        e.normalized_name: emb.embed_one(e.name)
        for e in (hub_ent, rare_a, rare_b)
    }

    with KnowledgeGraphStore(db_path, embedding_dim=32) as store:
        store.upsert_document(
            file_path=str((tmp_path / "doc.md").resolve()),
            file_name="doc.md",
            file_ext=".md",
            file_hash="hubhash",
            file_size=1000,
            mtime=1.0,
            temp_md_path=str(tmp_path / "doc.md"),
            chunks=chunks,
            chunk_embeddings=vecs,
            chunk_entities=chunk_ents,
            chunk_relations=chunk_rels,
            entity_embeddings=ent_vecs,
        )
        hub_id = store.conn.execute("SELECT id FROM entities WHERE normalized_name = 'megahub'").fetchone()["id"]
        rare_a_id = store.conn.execute("SELECT id FROM entities WHERE normalized_name = 'kalman filter'").fetchone()["id"]

        # Expand starting from both MegaHub and Kalman Filter
        expanded = store.expand_graph([hub_id, rare_a_id], hops=1, max_triples=10)
        chunk_scores = expanded["chunk_scores"]

        # MegaHub (df=50 > hub_cap=25) must NOT flood chunk_scores with 50 unrelated chunks
        assert len(chunk_scores) <= 5
        # The 2 specific chunks carrying Kalman Filter + Output Impedance must be top-ranked
        top_chunk_ids = sorted(chunk_scores.keys(), key=lambda cid: chunk_scores[cid], reverse=True)
        top_rows = store.get_chunks_by_ids(top_chunk_ids[:2])
        assert {top_rows[cid]["chunk_index"] for cid in top_chunk_ids[:2]} == {10, 11}
        # Rare neighbor relation is preserved
        assert any(t["source"] == "Kalman Filter" and t["target"] == "Output Impedance" for t in expanded["triples"])
    emb.close()


def test_japanese_heuristic_kg_rules_fts_and_custom_language_config(tmp_path: Path) -> None:
    from doc_rag.kg.languages import (
        clear_language_rule_cache,
        list_available_languages,
        resolve_language_rules_for_text,
    )
    from doc_rag.kg.store import _safe_fts_query

    assert "en" in list_available_languages()
    assert "ja" in list_available_languages()

    ja_doc = (
        "# 2025年度セキュリティ戦略.pdf\n"
        '<!-- doc_rag:loc label="ページ 1" -->\n'
        "## ページ 1\n"
        "### 第1章\n"
        "なお、株式会社サンプルは情報セキュリティ管理の強化に向けて事業継続計画（BCP）とゼロトラストを導入した。\n"
        "さらに、東京大学情報研究所は検索拡張生成（RAG）およびISO 27001を活用した脆弱性管理を行っている。\n"
        "表1および図2.1に示すように、ランサムウェア対策の目標復旧時間は4時間以内である。\n\n"
        '<!-- doc_rag:loc label="シート「クラウド移行計画」" -->\n'
        "## シート「クラウド移行計画」\n"
        "| 項目 | 内容 |\n"
        "| --- | --- |\n"
        "| アクセス制御 | ゼロトラストおよび多要素認証（MFA）を適用し、NIST 800-171Aに準拠する |\n"
        "| インシデント対応 | ランサムウェア検知後の初動対応と事業継続計画（BCP）を発動する |\n"
    )

    # Auto-detection activates both en + ja on mixed Japanese/English text
    resolved = resolve_language_rules_for_text(ja_doc, languages=["auto"])
    assert "en" in resolved.languages
    assert "ja" in resolved.languages

    res = extract_kg_heuristic(ja_doc, section_title="ページ 1", max_entities=15)
    by_norm = {e.normalized_name: e for e in res.entities}

    # Structural, positional, filename, and stopword noise must be filtered
    for banned in ("ページ 1", "第1章", "表1", "図2.1", "なお", "さらに", "項目", "内容", "2025年度セキュリティ戦略.pdf"):
        assert banned not in by_norm, f"Japanese noise entity should be filtered: {banned}"

    # High-signal Japanese & mixed entities should be extracted with proper types
    assert "株式会社サンプル" in by_norm and by_norm["株式会社サンプル"].entity_type == "ORG"
    assert "東京大学情報研究所" in by_norm and by_norm["東京大学情報研究所"].entity_type == "ORG"
    assert "事業継続計画" in by_norm
    assert "bcp" in by_norm
    assert "ゼロトラスト" in by_norm and by_norm["ゼロトラスト"].entity_type == "CONCEPT"
    assert "nist 800-171a" in by_norm
    assert "クラウド移行計画" in by_norm  # unwrapped from シート「...」
    assert "アクセス制御" in by_norm

    rel_triples = {(r.source.lower(), r.relation_type, r.target.lower()) for r in res.relations}
    assert ("bcp", "ABBREVIATION_OF", "事業継続計画") in rel_triples
    assert ("アクセス制御", "REFERENCES", "nist 800-171a") in rel_triples

    # Japanese FTS query strips Hiragana particles/suffixes and prefix-matches Kanji/Katakana compounds
    assert _safe_fts_query("ランサムウェアの復旧コストと事業継続計画について教えてください") == (
        '"ランサムウェア"* OR "復旧コスト"* OR "事業継続計画"*'
    )

    # End-to-end store + Japanese entity search + KG retrieval
    db_path = tmp_path / "ja_kg.db"
    cfg = AppConfig()
    cfg.embedding.provider = "hash"
    cfg.embedding.dimension = 64
    cfg.search.vector_weight = 0.0
    cfg.search.fts_weight = 0.0
    cfg.search.graph_weight = 1.0
    emb = EmbeddingClient(cfg.embedding)
    src_file = tmp_path / "ja_sec.md"
    src_file.write_text(ja_doc, encoding="utf-8")
    chunks = chunk_markdown_document(ja_doc, source_path=src_file, chunk_size=600, chunk_overlap=50)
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
    ent_vecs = {k: emb.embed_one(v.name) for k, v in unique_ents.items()}

    with KnowledgeGraphStore(db_path, embedding_dim=64) as store:
        store.upsert_document(
            file_path=str(src_file.resolve()),
            file_name=src_file.name,
            file_ext=".md",
            file_hash="jahash",
            file_size=len(ja_doc.encode("utf-8")),
            mtime=1.0,
            temp_md_path=str(src_file),
            chunks=chunks,
            chunk_embeddings=chunk_vecs,
            chunk_entities=chunk_ents,
            chunk_relations=chunk_rels,
            entity_embeddings=ent_vecs,
        )
        matched_eids = store.search_entities_by_text("事業継続計画とゼロトラストについて", limit=5)
        assert len(matched_eids) >= 1
        engine = HybridSearchEngine(store=store, embedding_client=emb, llm_client=None, config=cfg.search)
        hits, triples = engine.retrieve("アクセス制御とNIST 800-171Aの関係は？", top_k=3)
        assert len(hits) >= 1
        assert len(triples) >= 1
    emb.close()

    # Custom language TOML directory can add a brand-new language config without modifying code
    custom_dir = tmp_path / "custom_langs"
    custom_dir.mkdir()
    (custom_dir / "custom.toml").write_text(
        'code = "custom"\n'
        'name = "Custom"\n'
        "[lists]\n"
        'stop_entities = ["ignoredtoken"]\n'
        "[[extractors]]\n"
        'name = "custom_code"\n'
        'pattern = "(PROJ-[0-9]{4})"\n'
        'entity_type = "PRODUCT"\n'
        "priority = 3.5\n"
        'description = "Custom project code"\n',
        encoding="utf-8",
    )
    clear_language_rule_cache()
    try:
        assert "custom" in list_available_languages(rules_dir=custom_dir)
        custom_res = extract_kg_heuristic(
            "Launch PROJ-2026 and skip IgnoredToken.",
            languages=["en", "custom"],
            rules_dir=custom_dir,
        )
        custom_map = {e.normalized_name: e for e in custom_res.entities}
        assert "proj-2026" in custom_map
        assert custom_map["proj-2026"].entity_type == "PRODUCT"
        assert "ignoredtoken" not in custom_map
    finally:
        clear_language_rule_cache()


def test_harrier_prefix_header_repeating_table_chunker_and_nondestructive_kg(tmp_path: Path) -> None:
    from doc_rag.llm.client import _prepare_embedding_inputs

    # 1) Harrier / Qwen3 query prefix applied only to queries, not documents
    q_in = _prepare_embedding_inputs("harrier-oss-v1-270m", ["訪日外国人流動データ"], is_query=True)
    d_in = _prepare_embedding_inputs("harrier-oss-v1-270m", ["訪日外国人流動データ"], is_query=False)
    assert q_in[0].startswith("Instruct:") and "Query: 訪日外国人流動データ" in q_in[0]
    assert d_in[0] == "訪日外国人流動データ"

    # 2) Header-repeating table chunking preserves column header row across split chunks
    table_lines = [
        '<!-- doc_rag:loc label="Page 1" -->',
        "### Table 1",
        "| City | 2023 | 2024 |",
        "| --- | --- | --- |",
    ] + [f"| City_{i:02d} | {i * 10} | {i * 20} |" for i in range(1, 25)]
    md = "\n".join(table_lines) + "\n"
    src = tmp_path / "tbl.md"
    src.write_text(md, encoding="utf-8")
    chunks = chunk_markdown_document(md, source_path=src, chunk_size=260, chunk_overlap=40)
    assert len(chunks) >= 3
    for ch in chunks:
        assert "| City | 2023 | 2024 |" in ch.content
        assert "| --- | --- | --- |" in ch.content


def test_auto_enable_linked_graph_only_after_link_and_reset_on_reindex(tmp_path: Path) -> None:
    from doc_rag.config import AppConfig, EmbeddingConfig, SearchConfig
    from doc_rag.kg.linker import KnowledgeGraphLinker
    from doc_rag.models import EntityItem, RelationItem

    db_path = tmp_path / "kg.db"
    emb = EmbeddingClient(EmbeddingConfig(provider="hash", dimension=64))
    src = tmp_path / "guide.md"
    md = '<!-- doc_rag:loc label="Page 1" -->\n# Guide\n\nJapan National Tourism Organization (JNTO) publishes the Travel Handbook.\n'
    src.write_text(md, encoding="utf-8")
    chunks = chunk_markdown_document(md, source_path=src, chunk_size=500, chunk_overlap=50)
    chunk_vecs = emb.embed_texts([c.content for c in chunks])
    ents = [
        EntityItem(name="JNTO", entity_type="ORG"),
        EntityItem(name="Travel Handbook", entity_type="PRODUCT"),
    ]
    rels = [RelationItem(source="Travel Handbook", target="JNTO", relation_type="PUBLISHED_BY")]
    ent_vecs = {e.normalized_name: emb.embed_one(e.name) for e in ents}

    with KnowledgeGraphStore(db_path=db_path, embedding_dim=64) as store:
        # 1) Freshly indexed (NOT linked): graph must stay disabled under default SearchConfig
        store.upsert_document(
            file_path=str(src),
            file_name=src.name,
            file_ext=".md",
            file_hash="h1",
            file_size=len(md),
            mtime=1.0,
            temp_md_path=str(src),
            chunks=chunks,
            chunk_embeddings=chunk_vecs,
            chunk_entities=[ents],
            chunk_relations=[rels],
            entity_embeddings=ent_vecs,
        )
        default_engine = HybridSearchEngine(store=store, embedding_client=emb, config=SearchConfig())
        assert default_engine._effective_graph_weight() == 0.0
        hits_unlinked, triples_unlinked = default_engine.retrieve("JNTO Travel Handbook")
        assert hits_unlinked and all(h.graph_rank is None for h in hits_unlinked)
        assert triples_unlinked == []

        # 2) Run Stage-2 `link`: graph auto-enables at `linked_graph_weight` (0.15)
        cfg = AppConfig()
        cfg.paths.db_path = db_path
        cfg.embedding = EmbeddingConfig(provider="hash", dimension=64)
        cfg.linking.backend = "heuristic"
        with KnowledgeGraphLinker(cfg, store=store, embedding_client=emb) as linker:
            summary = linker.link_database(force=True)
            assert summary.documents_linked == 1

        assert store.get_meta_value("kg_linker_backend") == "heuristic"
        assert default_engine._effective_graph_weight() == 0.15
        hits_linked, _triples_linked = default_engine.retrieve("JNTO Travel Handbook")
        assert hits_linked and any(h.graph_rank is not None for h in hits_linked)

        # 3) Explicit opt-out (`auto_enable_linked_graph=False`) disables KG even on linked DB
        opt_out = HybridSearchEngine(
            store=store,
            embedding_client=emb,
            config=SearchConfig(graph_weight=0.0, auto_enable_linked_graph=False),
        )
        assert opt_out._effective_graph_weight() == 0.0
        hits_off, triples_off = opt_out.retrieve("JNTO Travel Handbook")
        assert hits_off and all(h.graph_rank is None for h in hits_off)
        assert triples_off == []

        # 4) Explicit `graph_weight > 0` overrides `linked_graph_weight`
        override = HybridSearchEngine(
            store=store,
            embedding_client=emb,
            config=SearchConfig(graph_weight=0.30),
        )
        assert override._effective_graph_weight() == 0.30

        # 5) Re-indexing the document via Stage-1 `upsert_document` clears stale link metadata
        store.upsert_document(
            file_path=str(src),
            file_name=src.name,
            file_ext=".md",
            file_hash="h2",
            file_size=len(md),
            mtime=2.0,
            temp_md_path=str(src),
            chunks=chunks,
            chunk_embeddings=chunk_vecs,
            chunk_entities=[ents],
            chunk_relations=[rels],
            entity_embeddings=ent_vecs,
        )
        assert store.get_meta_value("kg_linker_backend") == ""
        assert default_engine._effective_graph_weight() == 0.0
