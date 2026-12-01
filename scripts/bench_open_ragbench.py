#!/usr/bin/env python3
"""Open RAG Bench (vectara/open_ragbench) benchmark harness for doc-rag.

Subcommands:
  prepare        Download a stratified subset of arXiv PDFs into sample/data3
  eval-retrieval Run retrieval & ablation benchmarks (Vector, FTS5, KG, Hybrid)
  eval-rag       Run end-to-end RAG answer synthesis & scoring benchmark
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import re
import ssl
import statistics
import string
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

# Ensure repo src/ is importable if run directly
REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


HF_BASE = "https://huggingface.co/datasets/vectara/open_ragbench/resolve/main/pdf/arxiv"
META_FILES = ["pdf_urls.json", "queries.json", "qrels.json", "answers.json"]


def _ssl_context() -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    for candidate in [
        os.environ.get("SSL_CERT_FILE", ""),
        "/etc/ssl/certs/ca-certificates.crt",
        "/etc/pki/tls/certs/ca-bundle.crt",
    ]:
        if candidate and os.path.exists(candidate):
            ctx.load_verify_locations(candidate)
            break
    return ctx


def _download_bytes(url: str, timeout: int = 45, retries: int = 3) -> bytes:
    ctx = _ssl_context()
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "doc-rag-open-ragbench/0.1 (local RAG benchmark)",
                    "Accept": "application/pdf,application/json,*/*",
                },
            )
            with urllib.request.urlopen(req, context=ctx, timeout=timeout) as resp:
                return resp.read()
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            if isinstance(exc, urllib.error.HTTPError) and exc.code == 404:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed to download {url}: {last_err}")


def _ensure_raw_metadata(bench_dir: Path) -> tuple[dict[str, str], dict[str, Any], dict[str, Any], dict[str, str]]:
    raw_dir = bench_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for fname in META_FILES:
        dest = raw_dir / fname
        if not dest.exists():
            print(f"[prepare] Downloading {fname} from Hugging Face...", flush=True)
            data = _download_bytes(f"{HF_BASE}/{fname}", timeout=60)
            dest.write_bytes(data)
    pdf_urls = json.loads((raw_dir / "pdf_urls.json").read_text(encoding="utf-8"))
    queries = json.loads((raw_dir / "queries.json").read_text(encoding="utf-8"))
    qrels = json.loads((raw_dir / "qrels.json").read_text(encoding="utf-8"))
    answers = json.loads((raw_dir / "answers.json").read_text(encoding="utf-8"))
    return pdf_urls, queries, qrels, answers


def _download_one_pdf(doc_id: str, url: str, target_dir: Path) -> tuple[str, bool, str]:
    dest = target_dir / f"{doc_id}.pdf"
    if dest.exists() and dest.stat().st_size > 1024:
        with dest.open("rb") as f:
            if f.read(5) == b"%PDF-":
                return doc_id, True, "cached"
    try:
        # Polite jitter to avoid bursting arXiv
        time.sleep(random.uniform(0.15, 0.45))
        data = _download_bytes(url, timeout=60, retries=3)
        if not data.startswith(b"%PDF-") or len(data) < 1024:
            return doc_id, False, f"invalid PDF header ({len(data)} bytes)"
        tmp = target_dir / f".{doc_id}.pdf.part"
        tmp.write_bytes(data)
        tmp.replace(dest)
        return doc_id, True, f"{len(data):,} bytes"
    except Exception as exc:
        return doc_id, False, str(exc)


def cmd_prepare(args: argparse.Namespace) -> None:
    target_dir = Path(args.target).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    bench_dir = target_dir / ".bench"
    bench_dir.mkdir(parents=True, exist_ok=True)

    pdf_urls, queries, qrels, answers = _ensure_raw_metadata(bench_dir)

    doc_to_qids: dict[str, list[str]] = defaultdict(list)
    for qid, rel in qrels.items():
        did = rel["doc_id"]
        if did in pdf_urls and qid in queries:
            doc_to_qids[did].append(qid)

    all_pos = sorted(doc_to_qids.keys())
    all_neg = sorted(d for d in pdf_urls if d not in doc_to_qids)

    rng = random.Random(args.seed)

    # Stratify positive docs by dominant/rare modality presence so table/image queries are well represented
    def _doc_bucket(did: str) -> str:
        sources = {queries[q].get("source", "text") for q in doc_to_qids[did]}
        if "text-table-image" in sources:
            return "text-table-image"
        if "text-table" in sources:
            return "text-table"
        if "text-image" in sources:
            return "text-image"
        return "text"

    buckets: dict[str, list[str]] = defaultdict(list)
    for did in all_pos:
        buckets[_doc_bucket(did)].append(did)
    for b_list in buckets.values():
        rng.shuffle(b_list)

    # Proportional stratified ordering of positive docs
    pos_pool: list[str] = []
    bucket_names = sorted(buckets.keys())
    bucket_fracs = {b: len(buckets[b]) / len(all_pos) for b in bucket_names}
    quotas = {b: max(1, round(bucket_fracs[b] * args.num_pos)) for b in bucket_names}
    # Adjust rounding
    while sum(quotas.values()) > args.num_pos:
        largest = max(quotas, key=lambda k: quotas[k])
        quotas[largest] -= 1
    while sum(quotas.values()) < args.num_pos:
        largest = max(bucket_fracs, key=lambda k: bucket_fracs[k])
        quotas[largest] += 1

    # Primary picks + overflow backups
    pos_primary: list[str] = []
    pos_backup: list[str] = []
    for b in bucket_names:
        q = min(quotas[b], len(buckets[b]))
        pos_primary.extend(buckets[b][:q])
        pos_backup.extend(buckets[b][q:])
    rng.shuffle(pos_backup)
    pos_queue = pos_primary + pos_backup

    neg_queue = list(all_neg)
    rng.shuffle(neg_queue)

    def _fetch_n(queue: list[str], target_n: int, label: str) -> tuple[list[str], list[dict[str, str]]]:
        succeeded: list[str] = []
        failed: list[dict[str, str]] = []
        idx = 0
        workers = max(1, args.workers)
        while len(succeeded) < target_n and idx < len(queue):
            needed = target_n - len(succeeded)
            batch = queue[idx : idx + needed]
            idx += len(batch)
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                futs = {
                    ex.submit(_download_one_pdf, did, pdf_urls[did], target_dir): did
                    for did in batch
                }
                for fut in concurrent.futures.as_completed(futs):
                    did, ok, info = fut.result()
                    if ok:
                        succeeded.append(did)
                        if len(succeeded) % 10 == 0 or len(succeeded) == target_n:
                            print(f"[prepare] {label}: {len(succeeded)}/{target_n} ready (last: {did}, {info})", flush=True)
                    else:
                        failed.append({"doc_id": did, "error": info})
                        print(f"[prepare] {label} FAILED {did}: {info}", flush=True)
        return sorted(succeeded), failed

    t0 = time.perf_counter()
    print(
        f"[prepare] Downloading {args.num_pos} positive + {args.num_neg} hard-negative PDFs into {target_dir}...",
        flush=True,
    )
    pos_docs, pos_failed = _fetch_n(pos_queue, args.num_pos, "positive")
    neg_docs, neg_failed = _fetch_n(neg_queue, args.num_neg, "hard-negative")
    elapsed = time.perf_counter() - t0

    selected_docs = set(pos_docs) | set(neg_docs)
    # Remove any stray PDFs not in selected_docs? Only if --clean is set; otherwise keep clean.
    sub_queries: dict[str, Any] = {}
    sub_qrels: dict[str, Any] = {}
    sub_answers: dict[str, str] = {}
    for did in pos_docs:
        for qid in doc_to_qids[did]:
            sub_queries[qid] = queries[qid]
            sub_qrels[qid] = qrels[qid]
            if qid in answers:
                sub_answers[qid] = answers[qid]

    total_bytes = sum((target_dir / f"{did}.pdf").stat().st_size for did in selected_docs)
    manifest = {
        "dataset": "vectara/open_ragbench (pdf/arxiv)",
        "seed": args.seed,
        "target_dir": str(target_dir),
        "positive_docs": pos_docs,
        "negative_docs": neg_docs,
        "num_positive_docs": len(pos_docs),
        "num_negative_docs": len(neg_docs),
        "num_total_docs": len(selected_docs),
        "num_queries": len(sub_queries),
        "total_pdf_bytes": total_bytes,
        "download_seconds": round(elapsed, 2),
        "query_type_counts": dict(Counter(v.get("type", "unknown") for v in sub_queries.values())),
        "query_source_counts": dict(Counter(v.get("source", "unknown") for v in sub_queries.values())),
        "failed_downloads": pos_failed + neg_failed,
    }

    (bench_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (bench_dir / "queries.json").write_text(json.dumps(sub_queries, indent=2), encoding="utf-8")
    (bench_dir / "qrels.json").write_text(json.dumps(sub_qrels, indent=2), encoding="utf-8")
    (bench_dir / "answers.json").write_text(json.dumps(sub_answers, indent=2), encoding="utf-8")

    print("\n=== Open RAG Bench Dataset Prepared ===")
    print(f"Target dir      : {target_dir}")
    print(f"Positive PDFs   : {len(pos_docs)}")
    print(f"Hard-neg PDFs   : {len(neg_docs)}")
    print(f"Total size      : {total_bytes / (1024 * 1024):.1f} MB ({elapsed:.1f}s)")
    print(f"Eval queries    : {len(sub_queries)}")
    print(f"Query types     : {manifest['query_type_counts']}")
    print(f"Query sources   : {manifest['query_source_counts']}")
    if manifest["failed_downloads"]:
        print(f"Failed & replaced: {len(manifest['failed_downloads'])}")


# ---------------------------------------------------------------------------
# IR & RAG Evaluation Metrics
# ---------------------------------------------------------------------------


def _doc_id_from_filename(file_name: str) -> str:
    return Path(file_name).stem


def _compute_ir_metrics(ranked_doc_ids: list[str], gold_doc_id: str) -> dict[str, float]:
    """Compute single-relevant-doc IR metrics (open_ragbench has 1 gold doc per query)."""
    rank: int | None = None
    for idx, did in enumerate(ranked_doc_ids, start=1):
        if did == gold_doc_id:
            rank = idx
            break

    def hit_at(k: int) -> float:
        return 1.0 if (rank is not None and rank <= k) else 0.0

    def ndcg_at(k: int) -> float:
        if rank is None or rank > k:
            return 0.0
        return 1.0 / math.log2(rank + 1)

    def mrr_at(k: int) -> float:
        if rank is None or rank > k:
            return 0.0
        return 1.0 / rank

    return {
        "recall@1": hit_at(1),
        "recall@3": hit_at(3),
        "recall@5": hit_at(5),
        "recall@8": hit_at(8),
        "recall@10": hit_at(10),
        "recall@20": hit_at(20),
        "mrr@10": mrr_at(10),
        "ndcg@5": ndcg_at(5),
        "ndcg@10": ndcg_at(10),
    }


def _aggregate_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = list(rows[0].keys())
    return {k: round(sum(r[k] for r in rows) / len(rows), 4) for k in keys}


def _dedup_doc_ranks(chunk_ids: list[int], chunk_to_doc: dict[int, str]) -> list[str]:
    seen: set[str] = set()
    docs: list[str] = []
    for cid in chunk_ids:
        did = chunk_to_doc.get(cid)
        if did and did not in seen:
            seen.add(did)
            docs.append(did)
    return docs


def cmd_eval_retrieval(args: argparse.Namespace) -> None:
    from doc_rag.config import SearchConfig, load_config
    from doc_rag.kg.store import KnowledgeGraphStore
    from doc_rag.llm.client import EmbeddingClient
    from doc_rag.search.hybrid import HybridSearchEngine

    target_dir = Path(args.target).resolve()
    bench_dir = target_dir / ".bench"
    queries = json.loads((bench_dir / "queries.json").read_text(encoding="utf-8"))
    qrels = json.loads((bench_dir / "qrels.json").read_text(encoding="utf-8"))

    cfg = load_config()
    cfg.apply_target_sibling_layout(target_dir)
    db_path = Path(args.db).resolve() if args.db else cfg.paths.db_path
    if not db_path.exists():
        raise FileNotFoundError(f"Index DB not found: {db_path}")

    print(f"[eval-retrieval] DB: {db_path}", flush=True)
    store = KnowledgeGraphStore(db_path, embedding_dim=cfg.embedding.dimension)
    emb = EmbeddingClient(cfg.embedding)
    stats = store.get_stats()
    print(f"[eval-retrieval] Index stats: {stats}", flush=True)

    # Pre-map chunk_id -> doc_id (filename stem) for fast ablation scoring
    chunk_to_doc: dict[int, str] = {}
    for row in store.conn.execute(
        "SELECT c.id AS cid, d.file_name AS fname FROM chunks c JOIN documents d ON d.id = c.doc_id"
    ):
        chunk_to_doc[int(row["cid"])] = _doc_id_from_filename(str(row["fname"]))

    indexed_docs = set(chunk_to_doc.values())
    qids = [qid for qid in sorted(queries.keys()) if qrels[qid]["doc_id"] in indexed_docs]
    skipped = len(queries) - len(qids)
    if skipped:
        print(f"[eval-retrieval] Note: {skipped} queries skipped because gold doc not in index.", flush=True)
    if args.limit > 0:
        qids = qids[: args.limit]

    # Production HybridSearchEngine (default config weights)
    top_k = args.top_k
    pool_k = max(top_k * 3, 20)
    rrf_k = cfg.search.rrf_k
    w_vec = cfg.search.vector_weight
    w_fts = cfg.search.fts_weight
    w_kg = cfg.search.graph_weight

    # Measure uncontended single-threaded production latency + per-stage breakdown on first 30 queries
    stage_lat: dict[str, list[float]] = defaultdict(list)
    prod_engine = HybridSearchEngine(store=store, embedding_client=emb, llm_client=None, config=cfg.search)
    for qid in qids[: min(30, len(qids))]:
        qtext = queries[qid]["query"]
        t0 = time.perf_counter()
        qvec = emb.embed_query(qtext)
        t1 = time.perf_counter()
        _ = store.search_vector_chunks(qvec, top_k=24)
        t2 = time.perf_counter()
        _ = store.search_fts_chunks(qtext, top_k=24)
        t3 = time.perf_counter()
        et = store.search_entities_by_text(qtext, limit=8)
        t4 = time.perf_counter()
        ev = store.search_vector_entities(qvec, top_k=8)
        t5 = time.perf_counter()
        seeds = list(dict.fromkeys(et + [e for e, _ in ev]))
        _ = store.expand_graph(seeds, hops=cfg.search.graph_hops)
        t6 = time.perf_counter()
        _hits, _tr = prod_engine.retrieve(qtext, top_k=8)
        t7 = time.perf_counter()
        stage_lat["embed_query"].append((t1 - t0) * 1000.0)
        stage_lat["vec_chunks"].append((t2 - t1) * 1000.0)
        stage_lat["fts_chunks"].append((t3 - t2) * 1000.0)
        stage_lat["ent_text_scan"].append((t4 - t3) * 1000.0)
        stage_lat["vec_entities"].append((t5 - t4) * 1000.0)
        stage_lat["expand_graph"].append((t6 - t5) * 1000.0)
        stage_lat["prod_hybrid_top8"].append((t7 - t6) * 1000.0)
    store.close()
    emb.close()

    modes = [
        "vector_only",
        "fts_only",
        "kg_only",
        "vector_fts",
        "hybrid_default",
    ]

    import threading

    tls = threading.local()

    def _get_worker_ctx() -> tuple[KnowledgeGraphStore, EmbeddingClient]:
        if not hasattr(tls, "store"):
            tls.store = KnowledgeGraphStore(db_path, embedding_dim=cfg.embedding.dimension)
            tls.emb = EmbeddingClient(cfg.embedding)
        return tls.store, tls.emb

    def _eval_one_query(qid: str) -> dict[str, Any]:
        w_store, w_emb = _get_worker_ctx()
        qobj = queries[qid]
        qtext = qobj["query"]
        qsource = qobj.get("source", "unknown")
        qtype = qobj.get("type", "unknown")
        gold_doc = qrels[qid]["doc_id"]

        t0 = time.perf_counter()
        qvec = w_emb.embed_query(qtext)
        t_emb = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        vec_res = w_store.search_vector_chunks(qvec, top_k=pool_k)
        t_vec = (time.perf_counter() - t1) * 1000.0
        vec_ranks = {cid: r for r, (cid, _d) in enumerate(vec_res, start=1)}

        t2 = time.perf_counter()
        fts_res = w_store.search_fts_chunks(qtext, top_k=pool_k)
        t_fts = (time.perf_counter() - t2) * 1000.0
        fts_ranks = {cid: r for r, (cid, _s) in enumerate(fts_res, start=1)}

        t3 = time.perf_counter()
        seed_entities: list[int] = []
        seen_eids: set[int] = set()
        for eid in w_store.search_entities_by_text(qtext, limit=8):
            if eid not in seen_eids:
                seen_eids.add(eid)
                seed_entities.append(eid)
        for eid, _d in w_store.search_vector_entities(qvec, top_k=8):
            if eid not in seen_eids:
                seen_eids.add(eid)
                seed_entities.append(eid)
        gdata = w_store.expand_graph(seed_entities, hops=cfg.search.graph_hops)
        graph_sorted = sorted(gdata["chunk_scores"].items(), key=lambda kv: kv[1], reverse=True)[:pool_k]
        t_kg = (time.perf_counter() - t3) * 1000.0
        graph_ranks = {cid: r for r, (cid, _s) in enumerate(graph_sorted, start=1)}

        vec_cids = [cid for cid, _ in vec_res]
        fts_cids = [cid for cid, _ in fts_res]
        kg_cids = [cid for cid, _ in graph_sorted]

        vf_cands = set(vec_ranks) | set(fts_ranks)
        vf_scores = {
            cid: (0.6667 / (rrf_k + vec_ranks[cid]) if cid in vec_ranks else 0.0)
            + (0.3333 / (rrf_k + fts_ranks[cid]) if cid in fts_ranks else 0.0)
            for cid in vf_cands
        }
        vf_cids = sorted(vf_cands, key=lambda c: vf_scores[c], reverse=True)

        # Exact production HybridSearchEngine.retrieve() RRF formula
        hyb_cands = set(vec_ranks) | set(fts_ranks) | set(graph_ranks)
        hyb_scores = {
            cid: (w_vec / (rrf_k + vec_ranks[cid]) if cid in vec_ranks else 0.0)
            + (w_fts / (rrf_k + fts_ranks[cid]) if cid in fts_ranks else 0.0)
            + (w_kg / (rrf_k + graph_ranks[cid]) if cid in graph_ranks else 0.0)
            for cid in hyb_cands
        }
        hybrid_cids = sorted(hyb_cands, key=lambda c: hyb_scores[c], reverse=True)[:top_k]

        top8 = hybrid_cids[:8]
        prec8 = sum(1 for cid in top8 if chunk_to_doc.get(cid) == gold_doc) / len(top8) if top8 else 0.0

        mode_cids = {
            "vector_only": vec_cids,
            "fts_only": fts_cids,
            "kg_only": kg_cids,
            "vector_fts": vf_cids,
            "hybrid_default": hybrid_cids,
        }
        mode_metrics = {
            m: _compute_ir_metrics(_dedup_doc_ranks(mode_cids[m], chunk_to_doc), gold_doc)
            for m in modes
        }
        return {
            "qid": qid,
            "gold_doc": gold_doc,
            "source": qsource,
            "type": qtype,
            "hybrid_top_docs": _dedup_doc_ranks(hybrid_cids, chunk_to_doc)[:10],
            "hybrid_chunk_prec@8": round(prec8, 4),
            "mode_metrics": mode_metrics,
            "lats": {
                "vector_only": t_emb + t_vec,
                "fts_only": t_fts,
                "kg_only": t_emb + t_kg,
                "vector_fts": t_emb + t_vec + t_fts,
                "hybrid_default": t_emb + t_vec + t_fts + t_kg,
            },
        }

    mode_rows: dict[str, list[dict[str, float]]] = {m: [] for m in modes}
    mode_by_source: dict[str, dict[str, list[dict[str, float]]]] = {m: defaultdict(list) for m in modes}
    mode_by_type: dict[str, dict[str, list[dict[str, float]]]] = {m: defaultdict(list) for m in modes}
    latencies_ms: dict[str, list[float]] = {m: [] for m in modes}
    hybrid_chunk_prec_at_8: list[float] = []
    per_query_records: list[dict[str, Any]] = []

    t_start = time.perf_counter()
    workers = max(1, args.workers)
    print(f"[eval-retrieval] Evaluating {len(qids)} queries across {workers} workers...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_eval_one_query, qid) for qid in qids]
        for i, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
            res = fut.result()
            hybrid_chunk_prec_at_8.append(res["hybrid_chunk_prec@8"])
            q_rec: dict[str, Any] = {
                "qid": res["qid"],
                "gold_doc": res["gold_doc"],
                "source": res["source"],
                "type": res["type"],
                "hybrid_top_docs": res["hybrid_top_docs"],
                "hybrid_chunk_prec@8": res["hybrid_chunk_prec@8"],
            }
            for m in modes:
                met = res["mode_metrics"][m]
                mode_rows[m].append(met)
                mode_by_source[m][res["source"]].append(met)
                mode_by_type[m][res["type"]].append(met)
                latencies_ms[m].append(res["lats"][m])
                q_rec[f"{m}_mrr10"] = met["mrr@10"]
            per_query_records.append(q_rec)

            if i % 50 == 0 or i == len(qids):
                h_mrr = sum(r["mrr@10"] for r in mode_rows["hybrid_default"]) / len(mode_rows["hybrid_default"])
                h_r5 = sum(r["recall@5"] for r in mode_rows["hybrid_default"]) / len(mode_rows["hybrid_default"])
                print(
                    f"[eval-retrieval] {i}/{len(qids)} queries done | hybrid MRR@10={h_mrr:.4f}, R@5={h_r5:.4f}",
                    flush=True,
                )

    total_sec = time.perf_counter() - t_start

    def _lat_summary(vals: list[float]) -> dict[str, float]:
        s = sorted(vals)
        p95 = s[min(len(s) - 1, int(len(s) * 0.95))]
        return {
            "mean_ms": round(statistics.mean(s), 2),
            "p50_ms": round(statistics.median(s), 2),
            "p95_ms": round(p95, 2),
        }

    summary = {
        "num_queries": len(qids),
        "top_k": top_k,
        "elapsed_seconds": round(total_sec, 2),
        "index_stats": stats,
        "hybrid_chunk_precision@8": round(statistics.mean(hybrid_chunk_prec_at_8), 4),
        "modes": {m: _aggregate_metrics(mode_rows[m]) for m in modes},
        "latency_concurrent": {m: _lat_summary(latencies_ms[m]) for m in modes},
        "latency_single_thread_stages": {k: _lat_summary(v) for k, v in stage_lat.items()},
        "by_source": {
            m: {src: {"n": len(rows), **_aggregate_metrics(rows)} for src, rows in sorted(mode_by_source[m].items())}
            for m in modes
        },
        "by_type": {
            m: {tp: {"n": len(rows), **_aggregate_metrics(rows)} for tp, rows in sorted(mode_by_type[m].items())}
            for m in modes
        },
    }

    out_path = bench_dir / "retrieval_results.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (bench_dir / "retrieval_per_query.json").write_text(json.dumps(per_query_records, indent=2), encoding="utf-8")

    print("\n=== Retrieval Ablation Summary ===")
    header = f"{'Mode':<16} {'R@1':>7} {'R@3':>7} {'R@5':>7} {'R@10':>7} {'MRR@10':>8} {'NDCG@5':>8} {'NDCG@10':>8}"
    print(header)
    print("-" * len(header))
    for m in modes:
        r = summary["modes"][m]
        print(
            f"{m:<16} {r['recall@1']:>7.4f} {r['recall@3']:>7.4f} {r['recall@5']:>7.4f} "
            f"{r['recall@10']:>7.4f} {r['mrr@10']:>8.4f} {r['ndcg@5']:>8.4f} {r['ndcg@10']:>8.4f}"
        )
    print("\n=== Single-Thread Stage Latency (30 queries, ms) ===")
    for k, v in summary["latency_single_thread_stages"].items():
        print(f"  {k:<20} mean={v['mean_ms']:>7.1f}  p50={v['p50_ms']:>7.1f}  p95={v['p95_ms']:>7.1f}")
    print(f"\nSaved full retrieval results to {out_path}")


# ---------------------------------------------------------------------------
# End-to-End RAG Answer Synthesis Evaluation
# ---------------------------------------------------------------------------

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_CITATION_RE = re.compile(r"\[(\d+)\]")


def _normalize_text(text: str) -> str:
    text = text.lower()
    text = "".join(ch if ch not in string.punctuation else " " for ch in text)
    text = _ARTICLES_RE.sub(" ", text)
    return " ".join(text.split())


def _token_f1(pred: str, gold: str) -> tuple[float, float, float]:
    pred_toks = _normalize_text(pred).split()
    gold_toks = _normalize_text(gold).split()
    if not pred_toks or not gold_toks:
        return 0.0, 0.0, 0.0
    common = Counter(pred_toks) & Counter(gold_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0, 0.0, 0.0
    prec = num_same / len(pred_toks)
    rec = num_same / len(gold_toks)
    f1 = 2 * prec * rec / (prec + rec)
    return prec, rec, f1


def _rouge_l_f1(pred: str, gold: str) -> float:
    p = _normalize_text(pred).split()
    g = _normalize_text(gold).split()
    if not p or not g:
        return 0.0
    # Bound token length to keep DP fast on verbose answers
    p = p[:300]
    g = g[:300]
    prev = [0] * (len(g) + 1)
    for tok in p:
        curr = [0] * (len(g) + 1)
        for j, gtok in enumerate(g, start=1):
            if tok == gtok:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = curr[j - 1] if curr[j - 1] >= prev[j] else prev[j]
        prev = curr
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    prec = lcs / len(p)
    rec = lcs / len(g)
    return 2 * prec * rec / (prec + rec)


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


_JUDGE_SYSTEM = (
    "You are a strict RAG answer evaluator. Compare the Candidate Answer against the Reference Answer "
    "for the given Question. Output ONLY valid JSON with keys: "
    '{"correctness": <int 1-5>, "completeness": <int 1-5>, "reason": "<short 1-sentence reason>"}. '
    "Scale: 1=wrong/refused/irrelevant, 2=mostly wrong or misses main point, 3=partially correct, "
    "4=mostly correct with minor omissions/extra noise, 5=fully accurate and aligned with reference."
)


def _judge_answer(llm_client: Any, question: str, gold: str, candidate: str) -> dict[str, Any]:
    prompt = (
        f"Question: {question}\n\n"
        f"Reference Answer: {gold}\n\n"
        f"Candidate Answer: {candidate}\n\n"
        "Respond with JSON only."
    )
    try:
        resp = llm_client.chat(
            messages=[
                {"role": "system", "content": _JUDGE_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            max_tokens=160,
        )
        raw = (resp.content or "").strip()
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if m:
            obj = json.loads(m.group(0))
            c = int(obj.get("correctness", 0))
            comp = int(obj.get("completeness", 0))
            if 1 <= c <= 5 and 1 <= comp <= 5:
                return {"correctness": c, "completeness": comp, "reason": str(obj.get("reason", ""))[:200]}
    except Exception as exc:
        return {"correctness": None, "completeness": None, "reason": f"judge_error: {exc}"}
    return {"correctness": None, "completeness": None, "reason": "parse_failed"}


def cmd_eval_rag(args: argparse.Namespace) -> None:
    from doc_rag.config import load_config
    from doc_rag.kg.store import KnowledgeGraphStore
    from doc_rag.llm.client import EmbeddingClient, LLMClient
    from doc_rag.search.hybrid import HybridSearchEngine

    target_dir = Path(args.target).resolve()
    bench_dir = target_dir / ".bench"
    queries = json.loads((bench_dir / "queries.json").read_text(encoding="utf-8"))
    qrels = json.loads((bench_dir / "qrels.json").read_text(encoding="utf-8"))
    answers = json.loads((bench_dir / "answers.json").read_text(encoding="utf-8"))

    cfg = load_config()
    cfg.apply_target_sibling_layout(target_dir)
    db_path = Path(args.db).resolve() if args.db else cfg.paths.db_path

    # Open store on main thread for retrieval, then parallelize LLM synthesis & judging across workers!
    store = KnowledgeGraphStore(db_path, embedding_dim=cfg.embedding.dimension)
    emb = EmbeddingClient(cfg.embedding)
    llm = LLMClient(cfg.llm)
    ok, msg = llm.health_check()
    if not ok:
        raise RuntimeError(f"LLM server is not reachable at {cfg.llm.base_url}: {msg}")

    indexed_docs = {
        _doc_id_from_filename(str(row["file_name"]))
        for row in store.conn.execute("SELECT file_name FROM documents")
    }
    valid_qids = [
        qid for qid in sorted(queries.keys())
        if qid in answers and qrels[qid]["doc_id"] in indexed_docs
    ]

    # Stratified sample if --sample > 0 and < len(valid_qids)
    if 0 < args.sample < len(valid_qids):
        rng = random.Random(args.seed)
        by_src: dict[str, list[str]] = defaultdict(list)
        for qid in valid_qids:
            by_src[queries[qid].get("source", "unknown")].append(qid)
        sampled: list[str] = []
        for src, lst in sorted(by_src.items()):
            rng.shuffle(lst)
            quota = max(1, round(len(lst) / len(valid_qids) * args.sample))
            sampled.extend(lst[:quota])
        sampled = sampled[: args.sample]
        eval_qids = sampled
    else:
        eval_qids = valid_qids

    print(
        f"[eval-rag] Evaluating {len(eval_qids)}/{len(valid_qids)} queries "
        f"(top_k={args.top_k}, workers={args.workers}, judge={args.judge})...",
        flush=True,
    )

    # Step 1: Retrieve hits in parallel across read-only SQLite connections
    import threading

    tls = threading.local()

    def _retrieve_one(qid: str) -> dict[str, Any]:
        if not hasattr(tls, "engine"):
            w_store = KnowledgeGraphStore(db_path, embedding_dim=cfg.embedding.dimension)
            w_emb = EmbeddingClient(cfg.embedding)
            tls.engine = HybridSearchEngine(store=w_store, embedding_client=w_emb, llm_client=None, config=cfg.search)
        qobj = queries[qid]
        qtext = qobj["query"]
        gold_doc = qrels[qid]["doc_id"]
        t0 = time.perf_counter()
        hits, triples = tls.engine.retrieve(qtext, top_k=args.top_k)
        ret_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "qid": qid,
            "query": qtext,
            "type": qobj.get("type", "unknown"),
            "source": qobj.get("source", "unknown"),
            "gold_doc": gold_doc,
            "gold_answer": answers[qid],
            "hits": hits,
            "triples": triples,
            "retrieval_ms": ret_ms,
        }

    store.close()
    prepared_items: list[dict[str, Any]] = []
    t_ret0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_retrieve_one, qid) for qid in eval_qids]
        for fut in concurrent.futures.as_completed(futs):
            prepared_items.append(fut.result())
    print(f"[eval-rag] Retrieval completed in {time.perf_counter() - t_ret0:.1f}s", flush=True)

    from doc_rag.search.hybrid import _ANSWER_SYSTEM_PROMPT

    def _run_one_llm(item: dict[str, Any]) -> dict[str, Any]:
        worker_llm = LLMClient(cfg.llm)
        hits = item["hits"]
        triples = item["triples"]
        context_blocks = [
            f"[{idx}] File: {h.file_path}\nPosition: {h.position_label}\nContent:\n{h.content}\n"
            for idx, h in enumerate(hits, start=1)
        ]
        kg_lines = [
            f"- ({t['source']}) --[{t['relation']}]--> ({t['target']})"
            + (f": {t['description']}" if t.get("description") else "")
            for t in triples[:12]
        ]
        user_prompt = f"Question: {item['query']}\n\n"
        if kg_lines:
            user_prompt += "Knowledge Graph Relations:\n" + "\n".join(kg_lines) + "\n\n"
        user_prompt += "Retrieved Document Excerpts:\n\n" + "\n---\n".join(context_blocks)

        t0 = time.perf_counter()
        llm_fallback = False
        llm_error = ""
        try:
            resp = worker_llm.chat(
                messages=[
                    {"role": "system", "content": _ANSWER_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.1,
                max_tokens=512,
            )
            answer = (resp.content or "").strip()
            if not answer:
                llm_fallback = True
                llm_error = "empty_response"
                answer = HybridSearchEngine._extractive_fallback_answer(hits)
        except Exception as exc:
            llm_fallback = True
            llm_error = str(exc)[:200]
            answer = HybridSearchEngine._extractive_fallback_answer(hits)
        gen_ms = (time.perf_counter() - t0) * 1000.0

        # Analyze citations
        cited_nums = sorted({int(m) for m in _CITATION_RE.findall(answer) if 1 <= int(m) <= len(hits)})
        cited_docs = [_doc_id_from_filename(hits[n - 1].file_name) for n in cited_nums]
        ctx_docs = [_doc_id_from_filename(h.file_name) for h in hits]
        gold_doc = item["gold_doc"]
        gold_in_ctx = gold_doc in ctx_docs
        gold_cited = gold_doc in cited_docs
        has_citation = len(cited_nums) > 0

        prec, rec, f1 = _token_f1(answer, item["gold_answer"])
        rl = _rouge_l_f1(answer, item["gold_answer"])

        judge_res = (
            _judge_answer(worker_llm, item["query"], item["gold_answer"], answer)
            if args.judge
            else {"correctness": None, "completeness": None, "reason": ""}
        )

        return {
            "qid": item["qid"],
            "query": item["query"],
            "type": item["type"],
            "source": item["source"],
            "gold_doc": gold_doc,
            "gold_in_context": gold_in_ctx,
            "has_citation": has_citation,
            "gold_cited": gold_cited,
            "cited_indices": cited_nums,
            "llm_fallback": llm_fallback,
            "llm_error": llm_error,
            "gold_answer": item["gold_answer"],
            "generated_answer": answer,
            "token_precision": round(prec, 4),
            "token_recall": round(rec, 4),
            "token_f1": round(f1, 4),
            "rouge_l": round(rl, 4),
            "judge_correctness": judge_res["correctness"],
            "judge_completeness": judge_res["completeness"],
            "judge_reason": judge_res["reason"],
            "retrieval_ms": round(item["retrieval_ms"], 2),
            "generation_ms": round(gen_ms, 2),
            "total_ms": round(item["retrieval_ms"] + gen_ms, 2),
        }

    t_gen0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = [ex.submit(_run_one_llm, item) for item in prepared_items]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
            results.append(fut.result())
            if idx % 20 == 0 or idx == len(prepared_items):
                avg_f1 = statistics.mean(r["token_f1"] for r in results)
                avg_cite = statistics.mean(1.0 if r["gold_cited"] else 0.0 for r in results)
                print(
                    f"[eval-rag] {idx}/{len(prepared_items)} synthesized | token_F1={avg_f1:.4f}, gold_cited={avg_cite:.3f}",
                    flush=True,
                )
    gen_total_sec = time.perf_counter() - t_gen0

    # Batch compute semantic similarity using FastEmbed
    print("[eval-rag] Computing semantic similarity (FastEmbed cosine)...", flush=True)
    pred_texts = [r["generated_answer"] or " " for r in results]
    gold_texts = [r["gold_answer"] or " " for r in results]
    pred_vecs = emb.embed_passages(pred_texts)
    gold_vecs = emb.embed_passages(gold_texts)
    for r, pv, gv in zip(results, pred_vecs, gold_vecs):
        r["semantic_sim"] = round(_cosine(pv, gv), 4)

    def _summarize_group(group: list[dict[str, Any]]) -> dict[str, Any]:
        if not group:
            return {}
        out: dict[str, Any] = {
            "n": len(group),
            "gold_in_context_rate": round(statistics.mean(1.0 if r["gold_in_context"] else 0.0 for r in group), 4),
            "has_citation_rate": round(statistics.mean(1.0 if r["has_citation"] else 0.0 for r in group), 4),
            "gold_cited_rate": round(statistics.mean(1.0 if r["gold_cited"] else 0.0 for r in group), 4),
            "llm_fallback_rate": round(statistics.mean(1.0 if r.get("llm_fallback") else 0.0 for r in group), 4),
            "token_f1": round(statistics.mean(r["token_f1"] for r in group), 4),
            "token_recall": round(statistics.mean(r["token_recall"] for r in group), 4),
            "rouge_l": round(statistics.mean(r["rouge_l"] for r in group), 4),
            "semantic_sim": round(statistics.mean(r["semantic_sim"] for r in group), 4),
            "gen_ms_p50": round(statistics.median(r["generation_ms"] for r in group), 1),
            "gen_ms_mean": round(statistics.mean(r["generation_ms"] for r in group), 1),
        }
        j_corr = [r["judge_correctness"] for r in group if r["judge_correctness"] is not None]
        j_comp = [r["judge_completeness"] for r in group if r["judge_completeness"] is not None]
        if j_corr:
            out["judge_correctness_mean"] = round(statistics.mean(j_corr), 3)
            out["judge_pass_rate_ge4"] = round(sum(1 for x in j_corr if x >= 4) / len(j_corr), 4)
            out["judge_scored_n"] = len(j_corr)
        if j_comp:
            out["judge_completeness_mean"] = round(statistics.mean(j_comp), 3)
        return out

    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_ctx: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        by_source[r["source"]].append(r)
        by_type[r["type"]].append(r)
        by_ctx["gold_in_context" if r["gold_in_context"] else "gold_missed"].append(r)

    summary = {
        "num_evaluated": len(results),
        "top_k": args.top_k,
        "llm_model": cfg.llm.model,
        "elapsed_seconds": round(gen_total_sec, 2),
        "overall": _summarize_group(results),
        "by_source": {k: _summarize_group(v) for k, v in sorted(by_source.items())},
        "by_type": {k: _summarize_group(v) for k, v in sorted(by_type.items())},
        "by_context_hit": {k: _summarize_group(v) for k, v in sorted(by_ctx.items())},
    }

    out_path = bench_dir / "rag_results.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (bench_dir / "rag_per_query.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n=== End-to-End RAG Summary ===")
    print(json.dumps(summary["overall"], indent=2))
    print(f"\nSaved full RAG results to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Open RAG Bench harness for doc-rag")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare", help="Download stratified arXiv PDF subset")
    p_prep.add_argument("--target", default="sample/data3")
    p_prep.add_argument("--num-pos", type=int, default=60)
    p_prep.add_argument("--num-neg", type=int, default=90)
    p_prep.add_argument("--workers", type=int, default=4)
    p_prep.add_argument("--seed", type=int, default=42)

    p_ret = sub.add_parser("eval-retrieval", help="Evaluate retrieval & ablations")
    p_ret.add_argument("--target", default="sample/data3")
    p_ret.add_argument("--db", default="")
    p_ret.add_argument("--top-k", type=int, default=20)
    p_ret.add_argument("--workers", type=int, default=8)
    p_ret.add_argument("--limit", type=int, default=0)

    p_rag = sub.add_parser("eval-rag", help="Evaluate end-to-end RAG synthesis")
    p_rag.add_argument("--target", default="sample/data3")
    p_rag.add_argument("--db", default="")
    p_rag.add_argument("--top-k", type=int, default=8)
    p_rag.add_argument("--sample", type=int, default=0, help="0 = evaluate all queries")
    p_rag.add_argument("--workers", type=int, default=4)
    p_rag.add_argument("--seed", type=int, default=42)
    p_rag.add_argument("--judge", action="store_true", default=True)
    p_rag.add_argument("--no-judge", dest="judge", action="store_false")

    args = parser.parse_args()
    if args.cmd == "prepare":
        cmd_prepare(args)
    elif args.cmd == "eval-retrieval":
        cmd_eval_retrieval(args)
    elif args.cmd == "eval-rag":
        cmd_eval_rag(args)


if __name__ == "__main__":
    main()
