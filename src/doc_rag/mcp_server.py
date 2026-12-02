"""MCP (Model Context Protocol) server exposing the doc-rag Knowledge Graph and Hybrid Search."""

from __future__ import annotations

from pathlib import Path
from typing import Any

try:
    from mcp.server.mcpserver import MCPServer as _MCPServer  # mcp >= 2.0

    _IS_MCP_V2 = True
except ImportError:  # pragma: no cover - mcp 1.x compatibility
    from mcp.server.fastmcp import FastMCP as _MCPServer  # type: ignore[no-redef]

    _IS_MCP_V2 = False


from doc_rag.config import AppConfig
from doc_rag.kg.store import KnowledgeGraphStore
from doc_rag.llm.client import EmbeddingClient, LLMClient
from doc_rag.ocr.paddle_ocr import PaddleOCRService
from doc_rag.search.hybrid import HybridSearchEngine
from doc_rag.search.snippet import extract_query_snippet


def create_mcp_server(config: AppConfig) -> Any:
    """Create an MCP server (mcp 2.x MCPServer or 1.x FastMCP) bound to sqlite-vec Knowledge Graph."""
    if _IS_MCP_V2:
        mcp = _MCPServer(name="doc-rag")
    else:
        mcp = _MCPServer(name="doc-rag", host=config.mcp.host, port=config.mcp.port)

    def _open_store() -> KnowledgeGraphStore:
        store = KnowledgeGraphStore(
            db_path=config.paths.db_path,
            embedding_dim=config.embedding.dimension,
        )
        config.embedding.dimension = store.embedding_dim
        return store

    @mcp.tool()
    def hybrid_search(
        query: str,
        top_k: int = 5,
        synthesize_answer: bool = False,
        include_full_content: bool = False,
        snippet_chars: int | None = None,
    ) -> dict[str, Any]:
        """Hybrid search (sqlite-vec vector + FTS5 BM25 + Knowledge Graph) returning compact query-focused snippets, exact file locations, and positions.

        Defaults to fast snippet-only retrieval (`synthesize_answer=False`, `top_k=5`) so each query
        stays low-latency and token-efficient (similar to web search); call `get_chunk_context(chunk_id)`
        to read the full text of specific hits. Set `synthesize_answer=True` to generate a local-LLM
        answer with compact citation stubs (without duplicating full chunks), or `include_full_content=True`
        to return full chunk text inline.
        """
        eff_snippet_chars = (
            max(80, min(4000, int(snippet_chars)))
            if snippet_chars is not None
            else config.search.snippet_chars
        )
        with _open_store() as store:
            emb = EmbeddingClient(config.embedding)
            llm = LLMClient(config.llm) if synthesize_answer else None
            try:
                engine = HybridSearchEngine(
                    store=store,
                    embedding_client=emb,
                    llm_client=llm,
                    config=config.search,
                )
                result = engine.search(
                    query=query,
                    top_k=top_k,
                    synthesize_answer=synthesize_answer,
                )
                return result.to_compact_dict(
                    snippet_chars=eff_snippet_chars,
                    citation_preview_chars=config.search.citation_preview_chars,
                    include_full_content=include_full_content,
                )
            finally:
                emb.close()
                if llm is not None:
                    llm.close()

    @mcp.tool()
    def search_knowledge_graph(entity_query: str, hops: int = 1) -> dict[str, Any]:
        """Query Knowledge Graph entities and traverse neighbor relations + linked file positions."""
        with _open_store() as store:
            emb = EmbeddingClient(config.embedding)
            try:
                seed_ids = store.search_entities_by_text(entity_query, limit=8)
                if len(seed_ids) < 5:
                    qvec = emb.embed_one(entity_query)
                    for eid, _dist in store.search_vector_entities(qvec, top_k=6):
                        if eid not in seed_ids:
                            seed_ids.append(eid)

                graph = store.expand_graph(seed_ids, hops=max(1, min(3, hops)))
                chunk_ids = list(graph["chunk_scores"].keys())[:6]
                chunks = store.get_chunks_by_ids(chunk_ids)
                locations = [
                    {
                        "chunk_id": cid,
                        "file_path": c["file_path"],
                        "file_name": c["file_name"],
                        "position": c["position_label"],
                        "snippet": extract_query_snippet(c["content"], entity_query, max_chars=300),
                    }
                    for cid, c in chunks.items()
                ]
                return {
                    "query": entity_query,
                    "entities": graph["entities"][:15],
                    "relations": graph["triples"][:12],
                    "linked_locations": locations,
                }
            finally:
                emb.close()

    @mcp.tool()
    def get_chunk_context(chunk_id: int, window: int = 1) -> dict[str, Any]:
        """Fetch full text, surrounding chunks, and exact file location/position for a chunk ID."""
        with _open_store() as store:
            data = store.get_chunk_with_neighbors(chunk_id=chunk_id, window=max(0, min(5, window)))
            if data is None:
                return {"error": f"Chunk ID {chunk_id} not found."}
            return data

    @mcp.tool()
    def list_indexed_documents() -> dict[str, Any]:
        """List all documents currently indexed in the Knowledge Graph with SHA-256 hashes and chunk counts."""
        with _open_store() as store:
            docs = store.list_documents()
            return {"count": len(docs), "documents": docs}

    @mcp.tool()
    def get_index_stats() -> dict[str, Any]:
        """Return Knowledge Graph statistics (document, chunk, entity, relation counts & sqlite-vec version)."""
        with _open_store() as store:
            return store.get_stats()

    @mcp.tool()
    def ocr_image_to_markdown(image_path: str, prefer_markdown_table: bool = True) -> dict[str, Any]:
        """Parse an image with PaddleOCR and return structured Markdown (with Markdown tables)."""
        service = PaddleOCRService(config.ocr)
        return service.parse_image_to_markdown(
            Path(image_path),
            prefer_markdown_table=prefer_markdown_table,
        )

    return mcp


def run_mcp_server(config: AppConfig) -> None:
    """Start the MCP server using the configured transport (`stdio`, `streamable-http`, or `sse`)."""
    server = create_mcp_server(config)
    if _IS_MCP_V2 and config.mcp.transport != "stdio":
        server.run(
            transport=config.mcp.transport,
            host=config.mcp.host,
            port=config.mcp.port,
        )
    else:
        server.run(transport=config.mcp.transport)
