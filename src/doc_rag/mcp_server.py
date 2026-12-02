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


import json
import os

from doc_rag.config import AppConfig
from doc_rag.kg.store import KnowledgeGraphStore
from doc_rag.llm.client import EmbeddingClient, LLMClient
from doc_rag.models import compact_position_label
from doc_rag.ocr.paddle_ocr import PaddleOCRService
from doc_rag.search.hybrid import HybridSearchEngine
from doc_rag.search.snippet import extract_query_snippet


def _dump_compact(payload: dict[str, Any]) -> str:
    """Minified JSON text (MCP's default dict serialization uses `indent=2` + duplicated structuredContent)."""
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str)


def _chunk_pos(row: dict[str, Any]) -> str:
    return compact_position_label(
        page_or_sheet=row.get("page_or_sheet"),
        section_title=row.get("section_title"),
        file_name=row.get("file_name"),
        start_line=row.get("start_line"),
        end_line=row.get("end_line"),
        fallback=str(row.get("position_label") or ""),
    )


def _register_tool(mcp: Any) -> Any:
    """`@mcp.tool(structured_output=False)` so text content is not echoed into structuredContent."""
    try:
        return mcp.tool(structured_output=False)
    except TypeError:  # pragma: no cover - older mcp 1.x without `structured_output`
        return mcp.tool()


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

    def _is_compact(compact: bool | None) -> bool:
        return config.mcp.compact if compact is None else bool(compact)

    def _emit(payload: dict[str, Any], compact: bool) -> str | dict[str, Any]:
        return _dump_compact(payload) if compact else payload

    tool = _register_tool(mcp)

    @tool
    def hybrid_search(
        query: str,
        top_k: int = 5,
        synthesize_answer: bool = False,
        include_full_content: bool = False,
        snippet_chars: int | None = None,
        compact: bool | None = None,
    ) -> str | dict[str, Any]:
        """Hybrid search (sqlite-vec vector + FTS5 BM25 + Knowledge Graph) returning deduplicated file locations and adaptive query-focused evidence.

        Defaults to fast 1-shot retrieval (`synthesize_answer=False`, `top_k=5`) with a rank-weighted
        budget so the top 1-2 hits return complete passages without needing a follow-up file read.
        Answer directly from the returned sources whenever sufficient; only call `get_chunk_context(chunk_id)`
        if a source marked `truncated: true` is missing needed detail. Set `synthesize_answer=True` to
        generate a local-LLM answer with compact citation stubs, or `include_full_content=True` for full chunks.
        Results are compact (minified, token-lean) by default; pass `compact=False` for the verbose payload
        with full chunk text, rank signals, and KG context.
        """
        use_compact = _is_compact(compact)
        eff_snippet_chars = (
            max(80, min(4000, int(snippet_chars)))
            if snippet_chars is not None
            else config.search.snippet_chars
        )
        eff_top_chars = config.search.top_snippet_chars if snippet_chars is None else None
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
                if not use_compact:
                    payload = result.to_dict()
                    payload["synthesized"] = result.synthesized
                    return payload
                return _dump_compact(
                    result.to_compact_dict(
                        snippet_chars=eff_snippet_chars,
                        top_snippet_chars=eff_top_chars,
                        max_total_chars=config.search.compact_max_total_chars,
                        citation_preview_chars=config.search.citation_preview_chars,
                        include_full_content=include_full_content,
                    )
                )
            finally:
                emb.close()
                if llm is not None:
                    llm.close()

    @tool
    def search_knowledge_graph(
        entity_query: str,
        hops: int = 1,
        compact: bool | None = None,
    ) -> str | dict[str, Any]:
        """Query Knowledge Graph entities and traverse neighbor relations + linked file positions.

        Compact by default: entities as `Name (TYPE)`, relations as `Source -[REL]-> Target #chunk_id`,
        deduplicated `files` map; pass `compact=False` for full entity/relation records.
        """
        use_compact = _is_compact(compact)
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
                if use_compact:
                    return _dump_compact(_compact_graph_payload(entity_query, graph, chunk_ids, chunks))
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

    @tool
    def get_chunk_context(chunk_id: int, window: int = 0, compact: bool | None = None) -> str | dict[str, Any]:
        """Fetch full text and exact file location/position for a chunk ID (set `window=1` only if neighboring chunks are also needed).

        Compact by default (short `pos` like `Page 29, L610-653`); pass `compact=False` for full position labels.
        """
        use_compact = _is_compact(compact)
        with _open_store() as store:
            data = store.get_chunk_with_neighbors(chunk_id=chunk_id, window=max(0, min(5, window)))
            if data is None:
                return _emit({"error": f"Chunk ID {chunk_id} not found."}, use_compact)
            if not use_compact:
                return data
            ids = [int(data["chunk_id"])] + [int(n["chunk_id"]) for n in data.get("neighbor_chunks", [])]
            rows = store.get_chunks_by_ids(ids)
            base_row = rows.get(int(data["chunk_id"]), {})
            out: dict[str, Any] = {
                "chunk_id": data["chunk_id"],
                "file": data["file_path"],
                "pos": _chunk_pos(base_row) if base_row else data["position"],
                "content": data["content"],
            }
            if data.get("neighbor_chunks"):
                out["neighbors"] = [
                    {
                        "chunk_id": n["chunk_id"],
                        "pos": _chunk_pos(rows[int(n["chunk_id"])]) if int(n["chunk_id"]) in rows else n["position"],
                        "content": n["content"],
                    }
                    for n in data["neighbor_chunks"]
                ]
            return _dump_compact(out)

    @tool
    def list_indexed_documents(compact: bool | None = None) -> str | dict[str, Any]:
        """List all documents currently indexed in the Knowledge Graph with chunk counts.

        Compact by default (`root` folder + relative file names + chunk counts); pass `compact=False`
        for SHA-256 hashes, sizes, temp Markdown paths, and index timestamps.
        """
        use_compact = _is_compact(compact)
        with _open_store() as store:
            docs = store.list_documents()
            if not use_compact:
                return {"count": len(docs), "documents": docs}
            return _dump_compact(_compact_documents_payload(docs))

    @tool
    def get_index_stats(compact: bool | None = None) -> str | dict[str, Any]:
        """Return Knowledge Graph statistics (document, chunk, entity, relation counts & sqlite-vec version)."""
        with _open_store() as store:
            return _emit(store.get_stats(), _is_compact(compact))

    @mcp.tool()
    def ocr_image_to_markdown(image_path: str, prefer_markdown_table: bool = True) -> dict[str, Any]:
        """Parse an image with PaddleOCR and return structured Markdown (with Markdown tables)."""
        service = PaddleOCRService(config.ocr)
        return service.parse_image_to_markdown(
            Path(image_path),
            prefer_markdown_table=prefer_markdown_table,
        )

    return mcp


def _compact_graph_payload(
    query: str,
    graph: dict[str, Any],
    chunk_ids: list[int],
    chunks: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    """Token-lean KG traversal result: no generic descriptions, deduplicated file refs."""
    entities: list[str] = []
    seen_ent: set[str] = set()
    for e in graph.get("entities", [])[:15]:
        name = str(e.get("name", "")).strip()
        if not name or name.lower() in seen_ent:
            continue
        seen_ent.add(name.lower())
        etype = str(e.get("entity_type", "")).strip()
        entities.append(f"{name} ({etype})" if etype else name)

    relations: list[str] = []
    seen_rel: set[tuple[str, str, str]] = set()
    for t in graph.get("triples", []):
        src = str(t.get("source", "")).strip()
        rel = str(t.get("relation", "")).strip()
        tgt = str(t.get("target", "")).strip()
        if not (src and rel and tgt):
            continue
        key = (src.lower(), rel.upper(), tgt.lower())
        if key in seen_rel:
            continue
        seen_rel.add(key)
        cid = t.get("chunk_id")
        relations.append(f"{src} -[{rel}]-> {tgt}" + (f" #{cid}" if cid is not None else ""))
        if len(relations) >= 12:
            break

    files: dict[str, str] = {}
    path_ref: dict[str, str] = {}
    locations: list[dict[str, Any]] = []
    for cid in chunk_ids:
        c = chunks.get(cid)
        if c is None:
            continue
        fp = str(c["file_path"])
        if fp not in path_ref:
            path_ref[fp] = f"f{len(files) + 1}"
            files[path_ref[fp]] = fp
        locations.append(
            {
                "chunk_id": cid,
                "file": path_ref[fp],
                "pos": _chunk_pos(c),
                "snippet": extract_query_snippet(c["content"], query, max_chars=240),
            }
        )
    return {
        "query": query,
        "entities": entities,
        "relations": relations,
        "files": files,
        "locations": locations,
    }


def _compact_documents_payload(docs: list[dict[str, Any]]) -> dict[str, Any]:
    """Indexed document list without hashes / temp paths / timestamps; paths relative to a common root."""
    paths = [str(d.get("file_path", "")) for d in docs if d.get("file_path")]
    root = ""
    if paths:
        try:
            common = os.path.commonpath(paths)
            root = common if len(paths) > 1 or not os.path.isfile(common) else os.path.dirname(common)
        except ValueError:  # mixed drives on Windows
            root = ""
    out_docs: list[dict[str, Any]] = []
    for d in docs:
        fp = str(d.get("file_path", ""))
        rel = os.path.relpath(fp, root) if root and fp else (d.get("file_name") or fp)
        out_docs.append({"id": d.get("id"), "file": rel, "chunks": d.get("chunk_count")})
    payload: dict[str, Any] = {"count": len(docs)}
    if root:
        payload["root"] = root
    payload["documents"] = out_docs
    return payload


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
