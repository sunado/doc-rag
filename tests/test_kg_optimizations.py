"""Tests for KG extraction optimizations: batching, compact JSON schema, smart routing/caching, and concurrency."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import httpx

from doc_rag.config import AppConfig, IndexingConfig, LLMConfig
from doc_rag.estimator import estimate_index_time
from doc_rag.indexer import DocumentIndexer
from doc_rag.kg import (
    KnowledgeGraphExtractor,
    KnowledgeGraphStore,
    chunk_markdown_document,
    should_use_heuristic_routing,
)
from doc_rag.kg.extractor import _merge_chunk_batch_text, _parse_kg_json
from doc_rag.llm.client import ChatResponse, LLMClient
from doc_rag.models import ChunkRecord, SourcePosition


class RecordingKGLLMClient:
    """Thread-safe stub LLM client that records prompts, response_format, and concurrency."""

    def __init__(self, response_json: dict[str, Any] | None = None, delay: float = 0.0) -> None:
        self.response_json = response_json or {
            "e": [
                ["Apollo Engine", "PRODUCT"],
                ["MiniCPM5", "TECH"],
                ["CloudGuard", "PRODUCT"],
                ["Acme Corp", "ORG"],
            ],
            "r": [
                ["Apollo Engine", "USES", "MiniCPM5"],
                ["Acme Corp", "BUILDS", "CloudGuard"],
            ],
        }
        self.delay = delay
        self.calls: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._in_flight = 0
        self.max_in_flight = 0

    def close(self) -> None:
        pass

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> ChatResponse:
        with self._lock:
            self._in_flight += 1
            if self._in_flight > self.max_in_flight:
                self.max_in_flight = self._in_flight
            self.calls.append(
                {
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "response_format": response_format,
                }
            )
        try:
            if self.delay > 0:
                time.sleep(self.delay)
            return ChatResponse(content=json.dumps(self.response_json))
        finally:
            with self._lock:
                self._in_flight -= 1


def _make_chunk(
    idx: int,
    content: str,
    *,
    page: str = "Page 1",
    section: str = "Overview",
    char_start: int = 0,
    char_end: int | None = None,
) -> ChunkRecord:
    end = char_end if char_end is not None else (char_start + len(content))
    return ChunkRecord(
        chunk_index=idx,
        content=content,
        position=SourcePosition(
            file_path="/tmp/doc.md",
            file_name="doc.md",
            page_or_sheet=page,
            section_title=section,
            start_line=idx * 10 + 1,
            end_line=idx * 10 + 10,
            char_start=char_start,
            char_end=end,
        ),
    )


def test_parse_kg_json_supports_compact_and_verbose_formats() -> None:
    compact_raw = json.dumps(
        {
            "e": [["MiniCPM5", "TECH"], ["sqlite-vec", "TECH"]],
            "r": [["MiniCPM5", "POWERS", "sqlite-vec"]],
        }
    )
    compact = _parse_kg_json(compact_raw, max_entities=12)
    assert compact is not None
    assert [e.name for e in compact.entities] == ["MiniCPM5", "sqlite-vec"]
    assert compact.entities[0].entity_type == "TECH"
    assert len(compact.relations) == 1
    assert compact.relations[0].relation_type == "POWERS"

    verbose_raw = json.dumps(
        {
            "entities": [
                {"name": "Acme Corp", "type": "ORG", "description": "Security vendor"},
                {"name": "CloudGuard", "type": "PRODUCT", "description": "Firewall"},
            ],
            "relations": [
                {"source": "Acme Corp", "target": "CloudGuard", "type": "launched", "description": "2026"},
            ],
        }
    )
    verbose = _parse_kg_json(verbose_raw, max_entities=12)
    assert verbose is not None
    assert len(verbose.entities) == 2
    assert verbose.entities[0].description == "Security vendor"
    assert verbose.relations[0].relation_type == "LAUNCHED"


def test_batching_merges_chunks_dedups_overlap_and_attributes_entities() -> None:
    overlap_line = "Shared architectural boundary line connecting both chunks cleanly."
    c0_text = (
        "Apollo Engine is our primary retrieval orchestration service using MiniCPM5 for local inference. "
        "It handles high-throughput indexing across enterprise document repositories.\n"
        + overlap_line
    )
    c1_text = (
        overlap_line
        + "\nAcme Corp builds CloudGuard to protect multi-cloud workloads and enforce zero-trust policies "
        "across production Kubernetes clusters."
    )
    c0 = _make_chunk(0, c0_text, char_start=0, char_end=len(c0_text))
    c1 = _make_chunk(
        1,
        c1_text,
        char_start=len(c0_text) - len(overlap_line),
        char_end=len(c0_text) - len(overlap_line) + len(c1_text),
    )

    merged, combined_sec = _merge_chunk_batch_text([c0, c1], chunk_overlap=150)
    assert merged.count(overlap_line) == 1
    assert combined_sec == "Overview"

    cfg = IndexingConfig(
        extract_kg_with_llm=True,
        kg_batch_chars=3200,
        kg_batch_max_chunks=4,
        kg_compact_schema=True,
        kg_use_json_schema=True,
        kg_max_tokens=320,
    )
    stub = RecordingKGLLMClient()
    extractor = KnowledgeGraphExtractor(stub, cfg)  # type: ignore[arg-type]

    results = extractor.extract_chunks([c0, c1], concurrency=1)
    assert len(results) == 2
    # Both chunks merged into 1 single LLM call
    assert len(stub.calls) == 1
    assert extractor.last_stats.llm_batches == 1
    assert extractor.last_stats.llm_calls == 1
    assert stub.calls[0]["max_tokens"] == 320
    assert stub.calls[0]["response_format"] is not None
    assert stub.calls[0]["response_format"]["type"] == "json_schema"

    # Entities & relations are accurately mapped back to the chunk where they appear
    c0_names = {e.name for e in results[0].entities}
    c1_names = {e.name for e in results[1].entities}
    assert "Apollo Engine" in c0_names
    assert "MiniCPM5" in c0_names
    assert "CloudGuard" not in c0_names
    assert "Acme Corp" in c1_names
    assert "CloudGuard" in c1_names
    assert any(r.source == "Apollo Engine" and r.target == "MiniCPM5" for r in results[0].relations)
    assert any(r.source == "Acme Corp" and r.target == "CloudGuard" for r in results[1].relations)


def test_smart_routing_and_content_hash_cache() -> None:
    cfg = IndexingConfig(
        extract_kg_with_llm=True,
        kg_smart_routing=True,
        kg_min_chunk_chars=140,
        kg_skip_tables=True,
        kg_cache_enabled=True,
        kg_batch_chars=0,  # disable batching to isolate routing + cache behavior
    )

    # Short chunk -> heuristic
    short_routed, short_reason = should_use_heuristic_routing("Short title line.", cfg)
    assert short_routed is True
    assert short_reason == "short"

    # Markdown table-dominant chunk -> heuristic
    table_chunk_text = "\n".join(
        [
            "| Service | Owner | Latency |",
            "| --- | --- | --- |",
            "| AuthAPI | Security | 12ms |",
            "| SearchAPI | Platform | 24ms |",
            "| BillingAPI | Finance | 18ms |",
            "| MetricsAPI | SRE | 15ms |",
        ]
    )
    table_routed, table_reason = should_use_heuristic_routing(table_chunk_text, cfg)
    assert table_routed is True
    assert table_reason == "table"

    # Prose chunk -> LLM
    prose = (
        "Apollo Engine integrates with MiniCPM5 and sqlite-vec to deliver hybrid vector, full-text, "
        "and knowledge graph retrieval across local enterprise document repositories."
    )
    prose_routed, _ = should_use_heuristic_routing(prose, cfg)
    assert prose_routed is False

    stub = RecordingKGLLMClient()
    extractor = KnowledgeGraphExtractor(stub, cfg)  # type: ignore[arg-type]

    chunks = [
        _make_chunk(0, "Short header."),
        _make_chunk(1, table_chunk_text, page="Sheet 'Metrics'"),
        _make_chunk(2, prose, page="Page 1"),
        _make_chunk(3, prose, page="Page 2"),  # identical content -> cache hit!
    ]
    results = extractor.extract_chunks(chunks, concurrency=1)
    assert len(results) == 4
    assert extractor.last_stats.heuristic_routed == 2
    assert extractor.last_stats.llm_calls == 1
    assert extractor.last_stats.cache_hits == 1
    assert len(stub.calls) == 1


def test_parallel_kg_extraction_runs_concurrently() -> None:
    cfg = IndexingConfig(
        extract_kg_with_llm=True,
        kg_batch_chars=0,  # 1 chunk per batch to create 4 independent batches
        kg_smart_routing=False,
        kg_cache_enabled=False,
    )
    stub = RecordingKGLLMClient(delay=0.08)
    extractor = KnowledgeGraphExtractor(stub, cfg)  # type: ignore[arg-type]

    chunks = [
        _make_chunk(
            i,
            f"Apollo Engine module {i} coordinates with MiniCPM5 to analyze enterprise compliance policies.",
            page=f"Page {i + 1}",
        )
        for i in range(4)
    ]
    results = extractor.extract_chunks(chunks, concurrency=4)
    assert len(results) == 4
    assert len(stub.calls) == 4
    assert stub.max_in_flight >= 2


def test_effective_kg_concurrency_auto_and_override() -> None:
    idx_auto = IndexingConfig(kg_concurrency=0)
    assert idx_auto.effective_kg_concurrency(LLMConfig(backend="llama-server", device="cpu")) == 1
    assert idx_auto.effective_kg_concurrency(LLMConfig(backend="llama-server", device="cuda")) == 4
    assert idx_auto.effective_kg_concurrency(LLMConfig(backend="llama-cpp-python", device="cuda")) == 1

    idx_custom = IndexingConfig(kg_concurrency=6)
    assert idx_custom.effective_kg_concurrency(LLMConfig(backend="llama-server", device="cpu")) == 6
    assert idx_custom.effective_kg_concurrency(LLMConfig(backend="llama-cpp-python", device="cuda")) == 1

    # KV cache quantization defaults: q8_0 on both CPU and CUDA (with Flash Attention), with explicit override support
    cpu_llm = LLMConfig(device="cpu")
    cuda_llm = LLMConfig(device="cuda")
    custom_llm = LLMConfig(device="cpu", cache_type_k="q4_0", cache_type_v="f16")
    assert cpu_llm.effective_cache_type_k() == "q8_0"
    assert cpu_llm.effective_cache_type_v() == "q8_0"
    assert cuda_llm.effective_cache_type_k() == "q8_0"
    assert cuda_llm.effective_cache_type_v() == "q8_0"
    assert custom_llm.effective_cache_type_k() == "q4_0"
    assert custom_llm.effective_cache_type_v() == "f16"


def test_llm_client_retries_without_response_format_on_http_400() -> None:
    seen_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        if "response_format" in body:
            return httpx.Response(400, json={"error": "unsupported response_format"})
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"e":[["Acme","ORG"]],"r":[]}'}}]},
        )

    cfg = LLMConfig(backend="llama-server", base_url="http://mock-llama/v1")
    client = LLMClient(cfg)
    client._http.close()
    client._http = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        resp1 = client.chat(
            messages=[{"role": "user", "content": "hi"}],
            response_format={"type": "json_schema", "json_schema": {"name": "t", "schema": {}}},
        )
        assert '"Acme"' in resp1.content
        assert len(seen_payloads) == 2
        assert "response_format" in seen_payloads[0]
        assert "response_format" not in seen_payloads[1]
        assert client._response_format_supported is False

        # Subsequent call skips response_format directly (1 HTTP request)
        resp2 = client.chat(
            messages=[{"role": "user", "content": "hi again"}],
            response_format={"type": "json_schema", "json_schema": {"name": "t", "schema": {}}},
        )
        assert '"Acme"' in resp2.content
        assert len(seen_payloads) == 3
        assert "response_format" not in seen_payloads[2]
    finally:
        client.close()


def test_llm_client_disables_thinking_by_default_and_retries_on_http_400() -> None:
    seen_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        if "chat_template_kwargs" in body:
            return httpx.Response(400, json={"error": "unsupported chat_template_kwargs"})
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "clean answer"}}]},
        )

    cfg = LLMConfig(backend="llama-server", base_url="http://mock-llama/v1")
    assert cfg.enable_thinking is False
    client = LLMClient(cfg)
    client._http.close()
    client._http = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        resp1 = client.chat(messages=[{"role": "user", "content": "hi"}])
        assert resp1.content == "clean answer"
        assert len(seen_payloads) == 2
        assert seen_payloads[0]["chat_template_kwargs"] == {"enable_thinking": False}
        assert "chat_template_kwargs" not in seen_payloads[1]
        assert client._chat_template_kwargs_supported is False

        resp2 = client.chat(messages=[{"role": "user", "content": "hi again"}])
        assert resp2.content == "clean answer"
        assert len(seen_payloads) == 3
        assert "chat_template_kwargs" not in seen_payloads[2]
    finally:
        client.close()


def test_indexer_end_to_end_with_optimized_llm_kg(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    doc_text = "\n\n".join(
        [
            "# Architecture",
            (
                "Apollo Engine uses MiniCPM5 for local entity extraction and hybrid search. "
                "The pipeline stores chunks inside sqlite-vec with FTS5 lexical scoring. " * 6
            ),
            "## Security",
            (
                "Acme Corp operates CloudGuard across multi-region deployments for zero-trust auditing. "
                "Automated telemetry streams report directly to the Security Operations Center. " * 6
            ),
        ]
    )
    (docs_dir / "arch.md").write_text(doc_text, encoding="utf-8")

    cfg = AppConfig()
    cfg.paths.temp_dir = tmp_path / ".temp"
    cfg.paths.db_path = tmp_path / ".data" / "kg.db"
    cfg.embedding.provider = "hash"
    cfg.embedding.dimension = 128
    cfg.ocr.enabled = False
    cfg.indexing.chunk_size = 500
    cfg.indexing.chunk_overlap = 80
    cfg.indexing.extract_kg_with_llm = True
    cfg.indexing.kg_batch_chars = 3200
    cfg.indexing.kg_batch_max_chunks = 4

    stub = RecordingKGLLMClient()
    progress: list[str] = []
    with DocumentIndexer(config=cfg, llm_client=stub) as indexer:  # type: ignore[arg-type]
        summary = indexer.index_folder(docs_dir, on_progress=progress.append)

    assert summary.indexed == 1
    assert summary.total_chunks >= 3
    # Batched: fewer LLM calls than total chunks
    assert 1 <= len(stub.calls) < summary.total_chunks
    assert any("LLM calls" in line for line in progress)

    with KnowledgeGraphStore(cfg.paths.db_path, embedding_dim=128) as store:
        stats = store.get_stats()
        assert stats["chunks"] == summary.total_chunks
        assert stats["entities"] >= 2
        assert stats["relations"] >= 1


def test_estimator_reflects_kg_optimizations(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "manual.md").write_text(
        "# System Manual\n\n" + ("Apollo Engine processes enterprise compliance reports locally. " * 120),
        encoding="utf-8",
    )

    cfg_unopt = AppConfig()
    cfg_unopt.apply_target_sibling_layout(docs_dir)
    cfg_unopt.embedding.provider = "hash"
    cfg_unopt.ocr.enabled = False
    cfg_unopt.indexing.chunk_size = 600
    cfg_unopt.indexing.extract_kg_with_llm = True
    cfg_unopt.indexing.kg_batch_chars = 0
    cfg_unopt.indexing.kg_compact_schema = False
    cfg_unopt.indexing.kg_smart_routing = False
    cfg_unopt.indexing.kg_concurrency = 1

    cfg_opt = AppConfig()
    cfg_opt.apply_target_sibling_layout(docs_dir)
    cfg_opt.embedding.provider = "hash"
    cfg_opt.ocr.enabled = False
    cfg_opt.indexing.chunk_size = 600
    cfg_opt.indexing.extract_kg_with_llm = True

    est_unopt = estimate_index_time(docs_dir, cfg_unopt, probe=False)
    est_opt = estimate_index_time(docs_dir, cfg_opt, probe=False)

    # Batching + compact schema should significantly reduce estimated KG duration
    assert est_opt.kg_seconds < est_unopt.kg_seconds * 0.35


def test_stage2_link_with_stub_gliner2_replaces_kg_and_is_incremental(tmp_path: Path) -> None:
    from doc_rag.config import LinkingConfig
    from doc_rag.kg.linker import (
        CJKTokenSplitter,
        GLiNER2KGExtractor,
        KnowledgeGraphLinker,
        parse_gliner2_output,
    )

    # 1) Verify CJKTokenSplitter splits Japanese Kanji/Katakana/Hiragana & keeps ASCII identifiers intact
    splitter = CJKTokenSplitter()
    toks = [t for t, _s, _e in splitter("国土交通省のFF-Dataは富山県で活用")]
    assert "ff-data" in toks
    assert "国" in toks and "富" in toks

    # 2) Verify parse_gliner2_output filters low-confidence endpoints, self-substrings, and dangling parens
    lcfg = LinkingConfig(threshold=0.40, relation_threshold=0.40, endpoint_min_confidence=0.35)
    raw = {
        "entities": {
            "organization": [{"text": "日本政府観光局（JNTO", "confidence": 0.96}],
            "product": [{"text": "訪日旅行データハンドブック", "confidence": 0.94}],
            "concept": [{"text": "ページ 1", "confidence": 0.99}],  # noise must be stripped
        },
        "relation_extraction": {
            "published_by": [
                {
                    "head": {"text": "訪日旅行データハンドブック", "confidence": 0.95},
                    "tail": {"text": "日本政府観光局（JNTO", "confidence": 0.80},
                    "confidence": 0.72,
                },
                {
                    # Low endpoint confidence -> must be dropped
                    "head": {"text": "JNTO", "confidence": 0.90},
                    "tail": {"text": "Noise", "confidence": 0.15},
                    "confidence": 0.60,
                },
                {
                    # Self-substring -> must be dropped
                    "head": {"text": "訪日旅行データハンドブック", "confidence": 0.90},
                    "tail": {"text": "データハンドブック", "confidence": 0.80},
                    "confidence": 0.80,
                },
            ]
        },
    }
    parsed = parse_gliner2_output(
        raw,
        source_text="日本政府観光局（JNTO）は訪日旅行データハンドブックを発行している。",
        config=lcfg,
    )
    ent_names = {e.name: e.entity_type for e in parsed.entities}
    assert ent_names["日本政府観光局"] == "ORG"
    assert ent_names["訪日旅行データハンドブック"] == "PRODUCT"
    assert "ページ 1" not in ent_names
    rel_set = {(r.source, r.relation_type, r.target) for r in parsed.relations}
    assert ("訪日旅行データハンドブック", "PUBLISHED_BY", "日本政府観光局") in rel_set
    assert ("JNTO", "ABBREVIATION_OF", "日本政府観光局") in rel_set
    assert len([r for r in parsed.relations if r.relation_type == "PUBLISHED_BY"]) == 1

    # 3) End-to-end Stage-1 `index` (heuristic) -> Stage-2 `link` (stub GLiNER2) without touching chunks
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "note.md").write_text(
        "# Security Health\n\nCarlota Sage founded Pocket CISO to improve Security Health over NIST Maturity Model.\n",
        encoding="utf-8",
    )
    cfg = AppConfig()
    cfg.paths.temp_dir = tmp_path / ".temp"
    cfg.paths.db_path = tmp_path / ".data" / "kg.db"
    cfg.embedding.provider = "hash"
    cfg.embedding.dimension = 64
    cfg.ocr.enabled = False
    cfg.indexing.extract_kg_with_llm = False
    cfg.linking.backend = "gliner2"
    cfg.linking.model = "stub/gliner2"

    with DocumentIndexer(config=cfg) as indexer:
        idx_summary = indexer.index_folder(docs_dir)
    assert idx_summary.indexed == 1

    class _StubSchema:
        def entities(self, _e: Any) -> "_StubSchema":
            return self
        def relations(self, _r: Any) -> "_StubSchema":
            return self

    class _StubGLiNER2:
        def __init__(self) -> None:
            self.calls = 0
        def create_schema(self) -> _StubSchema:
            return _StubSchema()
        def batch_extract(self, texts: list[str], *_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
            self.calls += 1
            return [
                {
                    "entities": {
                        "person": [{"text": "Carlota Sage", "confidence": 0.99}],
                        "organization": [{"text": "Pocket CISO", "confidence": 0.98}],
                        "product": [{"text": "Security Health", "confidence": 0.92}],
                    },
                    "relation_extraction": {
                        "founder_of": [
                            {
                                "head": {"text": "Carlota Sage", "confidence": 0.99},
                                "tail": {"text": "Pocket CISO", "confidence": 0.98},
                                "confidence": 0.91,
                            }
                        ]
                    },
                }
                for _ in texts
            ]

    stub_model = _StubGLiNER2()
    gliner_ext = GLiNER2KGExtractor(cfg.linking, model=stub_model)
    with KnowledgeGraphLinker(cfg, gliner_extractor=gliner_ext) as linker:
        s1 = linker.link_database()
        assert s1.documents_linked == 1
        assert s1.documents_skipped == 0
        assert s1.relation_types.get("FOUNDER_OF") == 1
        assert stub_model.calls == 1

        # Second call without --force skips already-linked doc
        s2 = linker.link_database(force=False)
        assert s2.documents_linked == 0
        assert s2.documents_skipped == 1
        assert stub_model.calls == 1

        # Force re-links cleanly
        s3 = linker.link_database(force=True)
        assert s3.documents_linked == 1
        assert stub_model.calls == 2

    with KnowledgeGraphStore(cfg.paths.db_path, embedding_dim=64) as store:
        stats = store.get_stats()
        assert stats["chunks"] == idx_summary.total_chunks
        assert store.get_meta_value("kg_linker_backend") == "gliner2"
        ent_types = {
            r["name"]: r["entity_type"]
            for r in store.conn.execute("SELECT name, entity_type FROM entities").fetchall()
        }
        assert ent_types.get("Carlota Sage") == "PERSON"
        assert ent_types.get("Pocket CISO") == "ORG"


def test_kg_linker_quality_guards_windows_and_dedup() -> None:
    from doc_rag.config import LinkingConfig
    from doc_rag.kg.linker import (
        GLiNER2KGExtractor,
        _prepare_gliner_windows,
        parse_gliner2_output,
    )

    lcfg = LinkingConfig(threshold=0.45, relation_threshold=0.62, endpoint_min_confidence=0.45)

    # 1) Entity hygiene, CJK vertical-space collapsing, org typing, and relation semantic guards
    source_text = (
        "出典：観光庁「訪日外国人消費動向調査」に基づき日本政府観光局（JNTO）が作成。\n"
        "国連世界観光機関（UNWTO）と観光庁は統計を連携する。\n"
        "設問項目（E1）および Joint Laboratory for Computing (JLESC) を参照。"
    )
    raw = {
        "entities": {
            "organization": [
                {"text": "日本政府観光局（JNTO）", "confidence": 0.95},
                {"text": "観光庁", "confidence": 0.93},
                {"text": "岩手県", "confidence": 0.88},  # prefecture must become LOCATION
            ],
            "location": [
                {"text": "日 本", "confidence": 0.92},
                {"text": "フ ラ ン ス", "confidence": 0.90},
                {"text": "高知", "confidence": 0.85},
            ],
            "metric": [
                {"text": "40 位", "confidence": 0.91},
                {"text": "75,000", "confidence": 0.89},
                {"text": "OCR Content", "confidence": 0.95},
            ],
            "concept": [
                {"text": "本書", "confidence": 0.95},
                {"text": "国連世界観光機関", "confidence": 0.90},  # org_patterns upgrades to ORG
                {"text": "船舶)券", "confidence": 0.90},  # unbalanced closing paren -> drop
                {"text": "□ 中国", "confidence": 0.90},  # OCR checkbox symbol -> drop
                {"text": "国籍", "confidence": 0.85},
            ],
            "technology": [
                {"text": "VFN", "confidence": 0.88},
            ],
        },
        "relation_extraction": {
            "founder_of": [
                # Non-PERSON source must be rejected
                {
                    "head": {"text": "日本政府観光局（JNTO）", "confidence": 0.92},
                    "tail": {"text": "観光庁", "confidence": 0.92},
                    "confidence": 0.85,
                }
            ],
            "created_by": [
                # ORG -> ORG and footnote compilation clause must be rejected
                {
                    "head": {"text": "観光庁", "confidence": 0.92},
                    "tail": {"text": "日本政府観光局（JNTO）", "confidence": 0.92},
                    "confidence": 0.85,
                }
            ],
            "located_in": [
                # Non-LOCATION target (`国籍`) must be rejected
                {
                    "head": {"text": "高知", "confidence": 0.85},
                    "tail": {"text": "国籍", "confidence": 0.85},
                    "confidence": 0.85,
                }
            ],
            "part_of": [
                # TECH code PART_OF LOCATION must be rejected
                {
                    "head": {"text": "VFN", "confidence": 0.88},
                    "tail": {"text": "フ ラ ン ス", "confidence": 0.90},
                    "confidence": 0.82,
                }
            ],
        },
    }
    parsed = parse_gliner2_output(raw, source_text=source_text, config=lcfg)
    ent_types = {e.name: e.entity_type for e in parsed.entities}

    # Hygiene checks
    assert "日本政府観光局" in ent_types and ent_types["日本政府観光局"] == "ORG"
    assert ent_types.get("JNTO") == "ORG"  # inherited ORG instead of TECH
    assert ent_types.get("国連世界観光機関") == "ORG"
    assert ent_types.get("UNWTO") == "ORG"
    assert ent_types.get("岩手県") == "LOCATION"
    assert "日本" in ent_types and "日 本" not in ent_types
    assert "フランス" in ent_types and "フ ラ ン ス" not in ent_types
    for bad in ("日本政府観光局（JNTO", "40 位", "75,000", "OCR Content", "本書", "船舶)券", "□ 中国", "E1"):
        assert bad not in ent_types

    # All 4 hallucinated semantic relations must be rejected; clean abbreviations remain
    rel_set = {(r.source, r.relation_type, r.target) for r in parsed.relations}
    assert ("JNTO", "ABBREVIATION_OF", "日本政府観光局") in rel_set
    assert ("UNWTO", "ABBREVIATION_OF", "国連世界観光機関") in rel_set
    assert not any(rt in {"FOUNDER_OF", "CREATED_BY", "LOCATED_IN", "PART_OF"} for _, rt, _ in rel_set)

    # 2) Windowing covers full 2000-char chunks & marks table-heavy windows for entity-only schema
    long_prose = "\n".join(f"Sentence {i} discusses Japanese tourism statistics and JNTO programs." for i in range(28))
    wins = _prepare_gliner_windows(long_prose, window_chars=950, overlap_chars=120, max_windows=3)
    assert len(wins) >= 2
    assert all(not is_tbl for _, is_tbl in wins)
    assert "Sentence 27" in wins[-1][0]

    table_chunk = "\n".join(
        [
            "| Prefecture | Arrivals | Share |",
            "| --- | --- | --- |",
            "| Tokyo | 15000000 | 42% |",
            "| Osaka | 11000000 | 31% |",
            "| Kyoto | 8000000 | 22% |",
        ]
    )
    tbl_wins = _prepare_gliner_windows(table_chunk, window_chars=950, overlap_chars=120, max_windows=3)
    assert len(tbl_wins) == 1 and tbl_wins[0][1] is True

    # Verify GLiNER2KGExtractor routes table windows to entity-only schema
    class _SchemaSpy:
        def __init__(self) -> None:
            self.has_rels = False

        def entities(self, _e: Any) -> "_SchemaSpy":
            return self

        def relations(self, _r: Any) -> "_SchemaSpy":
            self.has_rels = True
            return self

    class _ModelSpy:
        def __init__(self) -> None:
            self.seen_has_rels: list[bool] = []

        def create_schema(self) -> _SchemaSpy:
            return _SchemaSpy()

        def batch_extract(self, texts: list[str], schema: _SchemaSpy, **_kw: Any) -> list[dict[str, Any]]:
            self.seen_has_rels.extend([schema.has_rels] * len(texts))
            return [{} for _ in texts]

    spy = _ModelSpy()
    ext = GLiNER2KGExtractor(lcfg, model=spy)
    ext.extract_batch(["JNTO promotes tourism in Tokyo and Kyoto.", table_chunk])
    assert spy.seen_has_rels == [True, False]
