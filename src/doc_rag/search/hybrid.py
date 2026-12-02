"""Hybrid Search Engine: Vector (sqlite-vec) + Lexical (FTS5) + Knowledge Graph RRF + Grounded Citations."""

from __future__ import annotations

import logging
import re
from typing import Any

from doc_rag.config import SearchConfig
from doc_rag.kg.store import KnowledgeGraphStore
from doc_rag.llm.client import EmbeddingClient, LLMClient
from doc_rag.models import HybridSearchResponse, SearchHit

logger = logging.getLogger(__name__)

_DOC_MARKER_RE = re.compile(r"<!--\s*doc_rag:[^>]*-->")
_BARE_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+\S")


def _is_bare_heading_chunk(content: str) -> bool:
    """Return True for single-line heading-only chunks (e.g. `# filename.pdf`) with no body text."""
    cleaned = _DOC_MARKER_RE.sub("", content or "").strip()
    if not cleaned or len(cleaned) > 160:
        return False
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    return len(lines) == 1 and bool(_BARE_HEADING_RE.match(lines[0]))

_ANSWER_SYSTEM_PROMPT = (
    "You are a precise document RAG assistant. Answer the user's question using ONLY the provided "
    "source excerpts and Knowledge Graph facts. "
    "Always cite supporting evidence using bracketed source numbers like [1], [2], and mention the "
    "exact file name and position (page/sheet/section/lines) when relevant. "
    "If the sources do not contain the answer, clearly state what is missing."
)


class HybridSearchEngine:
    """Combines dense sqlite-vec retrieval, FTS5 BM25, and KG entity/relation traversal via RRF."""

    def __init__(
        self,
        store: KnowledgeGraphStore,
        embedding_client: EmbeddingClient,
        llm_client: LLMClient | None = None,
        config: SearchConfig | None = None,
    ) -> None:
        self.store = store
        self.embedding_client = embedding_client
        self.llm_client = llm_client
        self.config = config or SearchConfig()

    def _effective_graph_weight(self) -> float:
        """Resolve effective KG weight: explicit `graph_weight > 0`, else auto-enable only for `link`ed DBs."""
        if self.config.graph_weight > 0:
            return float(self.config.graph_weight)
        if self.config.auto_enable_linked_graph and hasattr(self.store, "get_meta_value"):
            if self.store.get_meta_value("kg_linker_backend"):
                return max(0.0, float(self.config.linked_graph_weight))
        return 0.0

    def retrieve(self, query: str, top_k: int | None = None) -> tuple[list[SearchHit], list[dict[str, Any]]]:
        """Run hybrid retrieval (Vector + FTS5 by default, plus KG traversal when enabled or DB was linked)."""
        k = top_k or self.config.top_k
        pool_k = max(k * 3, 20)
        rrf_k = self.config.rrf_k

        eff_graph_weight = self._effective_graph_weight()
        use_vec = self.config.vector_weight > 0
        use_fts = self.config.fts_weight > 0
        use_graph = eff_graph_weight > 0

        query_vec: list[float] | None = None
        if use_vec or use_graph:
            if hasattr(self.embedding_client, "embed_query"):
                query_vec = self.embedding_client.embed_query(query)
            else:
                query_vec = self.embedding_client.embed_one(query)

        # 1) Dense vector search via sqlite-vec
        vec_ranks: dict[int, int] = {}
        if use_vec and query_vec is not None:
            vec_results = self.store.search_vector_chunks(query_vec, top_k=pool_k)
            vec_ranks = {cid: rank for rank, (cid, _dist) in enumerate(vec_results, start=1)}

        # 2) Sparse lexical search via FTS5 BM25
        fts_ranks: dict[int, int] = {}
        if use_fts:
            fts_results = self.store.search_fts_chunks(query, top_k=pool_k)
            fts_ranks = {cid: rank for rank, (cid, _score) in enumerate(fts_results, start=1)}

        # 3) Optional Knowledge Graph support (skipped when graph_weight == 0 for low-latency Vector+FTS5)
        #    When combined with Vector/FTS, seeds from both the query and the top primary hits so KG
        #    bridges across chunk boundaries without demoting strong Vector+FTS matches (`g = None`).
        base_scores: dict[int, float] = {}
        for cid in set(vec_ranks) | set(fts_ranks):
            sc = 0.0
            if cid in vec_ranks:
                sc += self.config.vector_weight / (rrf_k + vec_ranks[cid])
            if cid in fts_ranks:
                sc += self.config.fts_weight / (rrf_k + fts_ranks[cid])
            base_scores[cid] = sc

        graph_ranks: dict[int, int] = {}
        chunk_entity_names: dict[int, list[str]] = {}
        triples: list[dict[str, Any]] = []
        if use_graph and query_vec is not None:
            seed_entities: list[int] = []
            seed_weights: dict[int, float] = {}
            seen_eids: set[int] = set()

            text_eids = self.store.search_entities_by_text(query, limit=8)
            for rank, eid in enumerate(text_eids):
                weight = 1.0 / (1.0 + 0.15 * rank)
                if eid not in seen_eids:
                    seen_eids.add(eid)
                    seed_entities.append(eid)
                seed_weights[eid] = max(seed_weights.get(eid, 0.0), weight)

            vec_ent_rows = self.store.search_vector_entities(query_vec, top_k=8)
            for rank, (eid, dist) in enumerate(vec_ent_rows):
                # Convert sqlite-vec L2 distance (on unit-normalized vectors) to cosine-like similarity
                sim = max(0.0, 1.0 - 0.5 * dist * dist) if dist <= 2.0 else (1.0 / (1.0 + dist))
                if eid in seen_eids:
                    seed_weights[eid] = min(1.5, seed_weights[eid] + 0.5 * sim)
                    continue
                # Skip very weak vector-only entity matches when we already have strong seeds
                if seed_entities and sim < 0.35:
                    continue
                seen_eids.add(eid)
                seed_entities.append(eid)
                seed_weights[eid] = max(0.15, sim * (0.9 / (1.0 + 0.1 * rank)))

            # Chunk-seeded KG expansion: bridge entities from the top 3 Vector+FTS chunks across chunk limits
            if base_scores and hasattr(self.store, "get_chunk_entities"):
                top_primary_cids = sorted(base_scores.keys(), key=lambda c: base_scores[c], reverse=True)[:3]
                for rank, eid in enumerate(self.store.get_chunk_entities(top_primary_cids, limit=6)):
                    if eid in seen_eids:
                        seed_weights[eid] = min(1.5, seed_weights[eid] + 0.25)
                    else:
                        seen_eids.add(eid)
                        seed_entities.append(eid)
                        seed_weights[eid] = 0.50 / (1.0 + 0.15 * rank)

            try:
                graph_data = self.store.expand_graph(
                    seed_entities,
                    hops=self.config.graph_hops,
                    seed_weights=seed_weights,
                )
            except TypeError:
                graph_data = self.store.expand_graph(seed_entities, hops=self.config.graph_hops)

            graph_chunk_scores: dict[int, float] = graph_data["chunk_scores"]
            graph_sorted = sorted(graph_chunk_scores.items(), key=lambda kv: kv[1], reverse=True)[:pool_k]
            graph_ranks = {cid: rank for rank, (cid, _sc) in enumerate(graph_sorted, start=1)}
            chunk_entity_names = graph_data["chunk_entity_names"]
            triples = graph_data["triples"]

        # 4) Non-destructive KG-as-Support fusion (full KG ranking when Vector & FTS are both disabled)
        candidate_ids = set(vec_ranks) | set(fts_ranks) | set(graph_ranks)
        if not candidate_ids:
            return [], triples

        has_primary = bool(base_scores)
        fused_scores: dict[int, float] = {}
        for cid in candidate_ids:
            if not has_primary:
                # Pure `kg_only` mode
                fused_scores[cid] = eff_graph_weight / (rrf_k + graph_ranks[cid]) if cid in graph_ranks else 0.0
                continue

            base = base_scores.get(cid, 0.0)
            if cid in graph_ranks:
                if base > 0.0:
                    # Bounded tie-breaker/corroboration bonus: supports Vector+FTS without overriding v=1,f=1
                    kg_bonus = (0.25 * eff_graph_weight) / (rrf_k + graph_ranks[cid])
                else:
                    # KG-only cross-chunk bridge candidate (can fill tail slots without displacing top primary hits)
                    kg_bonus = (0.45 * eff_graph_weight) / (rrf_k + graph_ranks[cid])
                fused_scores[cid] = base + kg_bonus
            else:
                fused_scores[cid] = base

        ranked_ids = sorted(candidate_ids, key=lambda cid: fused_scores[cid], reverse=True)
        fetch_ids = ranked_ids[: k + 6]
        chunk_rows = self.store.get_chunks_by_ids(fetch_ids)

        content_ids: list[int] = []
        heading_only_ids: list[int] = []
        for cid in fetch_ids:
            row = chunk_rows.get(cid)
            if not row:
                continue
            if _is_bare_heading_chunk(str(row["content"])):
                heading_only_ids.append(cid)
            else:
                content_ids.append(cid)
        # Prefer substantive chunks over lone `# filename` header chunks; keep header-only only as fallback
        top_ids = (content_ids if content_ids else heading_only_ids)[:k]

        hits: list[SearchHit] = []
        for cid in top_ids:
            row = chunk_rows.get(cid)
            if not row:
                continue
            hits.append(
                SearchHit(
                    chunk_id=cid,
                    doc_id=int(row["doc_id"]),
                    file_path=str(row["file_path"]),
                    file_name=str(row["file_name"]),
                    page_or_sheet=str(row["page_or_sheet"]),
                    section_title=str(row["section_title"]),
                    start_line=int(row["start_line"]),
                    end_line=int(row["end_line"]),
                    char_start=int(row["char_start"]),
                    char_end=int(row["char_end"]),
                    position_label=str(row["position_label"]),
                    content=str(row["content"]),
                    score=fused_scores[cid],
                    vector_rank=vec_ranks.get(cid),
                    fts_rank=fts_ranks.get(cid),
                    graph_rank=graph_ranks.get(cid),
                    matched_entities=chunk_entity_names.get(cid, []),
                )
            )

        return hits, triples

    def search(
        self,
        query: str,
        top_k: int | None = None,
        synthesize_answer: bool = True,
    ) -> HybridSearchResponse:
        """Run hybrid search and synthesize an answer with file location + position in file."""
        hits, triples = self.retrieve(query, top_k=top_k)
        if not hits:
            return HybridSearchResponse(
                query=query,
                answer="No relevant indexed documents were found for your query.",
                hits=[],
                graph_context=[],
            )

        if not synthesize_answer or self.llm_client is None:
            return HybridSearchResponse(
                query=query,
                answer=self._extractive_fallback_answer(hits),
                hits=hits,
                graph_context=triples,
            )

        max_ctx_chars = max(2000, int(getattr(self.config, "max_context_chars", 10000)))
        context_blocks: list[str] = []
        used_chars = 0
        for idx, hit in enumerate(hits, start=1):
            remaining = max_ctx_chars - used_chars
            if remaining <= 200 and context_blocks:
                break
            excerpt = hit.content[: max(200, remaining)]
            block = (
                f"[{idx}] File: {hit.file_path}\n"
                f"Position: {hit.position_label}\n"
                f"Content:\n{excerpt}\n"
            )
            context_blocks.append(block)
            used_chars += len(block)

        kg_lines: list[str] = []
        seen_kg_keys: set[tuple[str, str, str]] = set()
        for t in triples:
            k_trip = (str(t["source"]).lower(), str(t["relation"]), str(t["target"]).lower())
            if k_trip in seen_kg_keys:
                continue
            seen_kg_keys.add(k_trip)
            kg_lines.append(
                f"- ({t['source']}) --[{t['relation']}]--> ({t['target']})"
                + (f": {t['description']}" if t.get("description") else "")
            )
            if len(kg_lines) >= 12:
                break

        user_prompt = f"Question: {query}\n\n"
        if kg_lines:
            user_prompt += "Knowledge Graph Relations:\n" + "\n".join(kg_lines) + "\n\n"
        user_prompt += "Retrieved Document Excerpts:\n\n" + "\n---\n".join(context_blocks)

        synthesized = False
        try:
            resp = self.llm_client.chat(
                messages=[
                    {"role": "system", "content": _ANSWER_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.1,
            )
            answer = (resp.content or "").strip()
            if answer:
                synthesized = True
            else:
                answer = self._extractive_fallback_answer(hits)
        except Exception as exc:
            logger.warning("LLM answer synthesis unavailable (%s); returning extractive sources.", exc)
            answer = self._extractive_fallback_answer(hits)

        return HybridSearchResponse(
            query=query,
            answer=answer,
            hits=hits,
            graph_context=triples,
            synthesized=synthesized,
        )

    @staticmethod
    def _extractive_fallback_answer(hits: list[SearchHit]) -> str:
        top = hits[0]
        snippet = " ".join(top.content.split())[:420]
        return (
            f"Top matching passage from `{top.file_name}` ({top.position_label}):\n\n"
            f"{snippet}\n\n"
            f"(LLM synthesis was skipped or llama-server is offline; see ranked sources below with exact file locations & positions.)"
        )
