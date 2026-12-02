"""Read-only Knowledge Graph analytics, graph extraction, and file content reader for doc-rag Lens."""

from __future__ import annotations

import math
import os
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import sqlite_vec

from doc_rag.config import AppConfig
from doc_rag.kg.store import KnowledgeGraphStore
from doc_rag.llm.client import EmbeddingClient, LLMClient
from doc_rag.search.hybrid import HybridSearchEngine
from doc_rag.viewer.original_reader import read_original_document

_TEXT_LIKE_EXTS = {
    ".md",
    ".markdown",
    ".txt",
    ".csv",
    ".tsv",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".ini",
    ".cfg",
    ".xml",
    ".html",
    ".htm",
    ".py",
    ".js",
    ".ts",
    ".sql",
    ".log",
    "",
}


def _detect_communities(
    node_ids: list[int],
    edges: list[tuple[int, int, float]],
    max_iters: int = 18,
) -> dict[int, int]:
    """Deterministic weighted label propagation for entity community clusters."""
    if not node_ids:
        return {}
    adj: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for src, tgt, w in edges:
        if src == tgt:
            continue
        weight = max(0.1, float(w))
        adj[src].append((tgt, weight))
        adj[tgt].append((src, weight))

    labels: dict[int, int] = {nid: nid for nid in node_ids}
    ordered_nodes = sorted(node_ids, key=lambda n: (-len(adj.get(n, ())), n))

    for _ in range(max_iters):
        changed = False
        for nid in ordered_nodes:
            neighbors = adj.get(nid)
            if not neighbors:
                continue
            scores: dict[int, float] = defaultdict(float)
            for nb, w in neighbors:
                scores[labels[nb]] += w
            # Deterministic tie-breaking: highest weight, then smallest label id
            best_label = min(scores.items(), key=lambda kv: (-kv[1], kv[0]))[0]
            if best_label != labels[nid]:
                labels[nid] = best_label
                changed = True
        if not changed:
            break

    # Renumber communities sequentially by cluster size descending (0 = largest)
    counts = Counter(labels.values())
    ranked = [lbl for lbl, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]
    remap = {lbl: idx for idx, lbl in enumerate(ranked)}
    return {nid: remap[lbl] for nid, lbl in labels.items()}


def _compute_relative_paths(docs: list[dict[str, Any]]) -> dict[int, dict[str, str]]:
    """Compute clean relative path and parent folder label for each indexed document."""
    if not docs:
        return {}
    raw_paths = [str(d["file_path"]) for d in docs]
    try:
        common = os.path.commonpath(raw_paths) if len(raw_paths) > 1 else str(Path(raw_paths[0]).parent)
    except ValueError:
        common = ""

    result: dict[int, dict[str, str]] = {}
    for d in docs:
        doc_id = int(d["id"])
        fp = str(d["file_path"])
        if common:
            try:
                rel = os.path.relpath(fp, common)
            except ValueError:
                rel = d["file_name"]
        else:
            rel = d["file_name"]
        rel_posix = rel.replace("\\", "/")
        parts = rel_posix.split("/")
        folder = "/".join(parts[:-1]) if len(parts) > 1 else "."
        result[doc_id] = {
            "rel_path": rel_posix,
            "folder": folder,
            "root_dir": common,
        }
    return result


class GraphDataService:
    """Thread-safe SQLite query layer powering the doc-rag Lens UI."""

    def __init__(self, db_path: Path, config: AppConfig | None = None) -> None:
        self.db_path = db_path.expanduser().resolve()
        if not self.db_path.exists():
            raise FileNotFoundError(f"Knowledge graph database not found: {self.db_path}")
        self.config = config or AppConfig()
        self.config.paths.db_path = self.db_path
        self.config.paths.data_dir = self.db_path.parent
        self.config.paths.hash_file = self.db_path.parent / "hashes.json"

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.enable_load_extension(True)
            sqlite_vec.load(conn)
            conn.enable_load_extension(False)
        except Exception:
            # Non-vector graph queries still work even if extension load fails
            pass
        return conn

    def get_meta(self) -> dict[str, Any]:
        with self._connect() as conn:
            counts: dict[str, int] = {}
            for table in ("documents", "chunks", "entities", "relations"):
                row = conn.execute(f"SELECT COUNT(*) AS cnt FROM {table}").fetchone()
                counts[table] = int(row["cnt"]) if row else 0

            meta_rows = conn.execute("SELECT key, value FROM meta").fetchall()
            meta_map = {str(r["key"]): str(r["value"]) for r in meta_rows}

            try:
                vrow = conn.execute("SELECT vec_version() AS v").fetchone()
                vec_ver = str(vrow["v"]) if vrow else "unavailable"
            except Exception:
                vec_ver = "unavailable"

            doc_rows = conn.execute("SELECT file_path FROM documents").fetchall()
            root_folder = ""
            if doc_rows:
                paths = [str(r["file_path"]) for r in doc_rows]
                try:
                    root_folder = (
                        os.path.commonpath(paths)
                        if len(paths) > 1
                        else str(Path(paths[0]).parent)
                    )
                except ValueError:
                    root_folder = ""

            type_rows = conn.execute(
                "SELECT entity_type, COUNT(*) AS cnt FROM entities GROUP BY entity_type ORDER BY cnt DESC"
            ).fetchall()
            rel_rows = conn.execute(
                "SELECT relation_type, COUNT(*) AS cnt FROM relations GROUP BY relation_type ORDER BY cnt DESC"
            ).fetchall()

        return {
            "db_path": str(self.db_path),
            "db_name": self.db_path.name,
            "data_dir": str(self.db_path.parent),
            "root_folder": root_folder,
            "schema_version": meta_map.get("schema_version", "1"),
            "embedding_dim": int(meta_map.get("embedding_dim", self.config.embedding.dimension)),
            "sqlite_vec_version": vec_ver,
            "counts": counts,
            "entity_types": [{"type": str(r["entity_type"]), "count": int(r["cnt"])} for r in type_rows],
            "relation_types": [{"type": str(r["relation_type"]), "count": int(r["cnt"])} for r in rel_rows],
        }

    def list_documents(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT d.id, d.file_path, d.file_name, d.file_ext, d.file_hash,
                       d.file_size, d.mtime, d.temp_md_path, d.indexed_at,
                       COUNT(DISTINCT c.id) AS chunk_count,
                       COUNT(DISTINCT ce.entity_id) AS entity_count,
                       COUNT(DISTINCT r.id) AS relation_count
                FROM documents d
                LEFT JOIN chunks c ON c.doc_id = d.id
                LEFT JOIN chunk_entities ce ON ce.chunk_id = c.id
                LEFT JOIN relations r ON r.doc_id = d.id
                GROUP BY d.id
                ORDER BY d.file_path
                """
            ).fetchall()

        docs = [dict(r) for r in rows]
        rel_info = _compute_relative_paths(docs)
        for d in docs:
            doc_id = int(d["id"])
            info = rel_info.get(doc_id, {"rel_path": d["file_name"], "folder": "."})
            d["rel_path"] = info["rel_path"]
            d["folder"] = info["folder"]
            d["source_exists"] = Path(str(d["file_path"])).exists()
            d["temp_md_exists"] = bool(d["temp_md_path"]) and Path(str(d["temp_md_path"])).exists()
        return docs

    def get_graph(
        self,
        *,
        include_docs: bool = True,
        doc_id: int | None = None,
        entity_type: str | None = None,
        relation_type: str | None = None,
        max_nodes: int = 800,
    ) -> dict[str, Any]:
        """Build full interactive Lens graph payload (entities, documents, relations, communities, hotspots)."""
        with self._connect() as conn:
            doc_rows = conn.execute(
                """
                SELECT d.id, d.file_path, d.file_name, d.file_ext, d.file_size,
                       d.temp_md_path, d.indexed_at,
                       COUNT(DISTINCT c.id) AS chunk_count
                FROM documents d
                LEFT JOIN chunks c ON c.doc_id = d.id
                GROUP BY d.id
                ORDER BY d.file_path
                """
            ).fetchall()
            docs = [dict(r) for r in doc_rows]
            rel_info = _compute_relative_paths(docs)
            doc_by_id = {int(d["id"]): d for d in docs}

            # Entity stats: chunk mentions, doc spread, primary doc
            ent_rows = conn.execute(
                """
                SELECT e.id, e.name, e.normalized_name, e.entity_type, e.description,
                       COUNT(DISTINCT ce.chunk_id) AS chunk_count,
                       COUNT(DISTINCT c.doc_id) AS doc_count
                FROM entities e
                LEFT JOIN chunk_entities ce ON ce.entity_id = e.id
                LEFT JOIN chunks c ON c.id = ce.chunk_id
                GROUP BY e.id
                """
            ).fetchall()

            # Entity -> docs mapping (for document city layout and doc filtering)
            ed_rows = conn.execute(
                """
                SELECT ce.entity_id, c.doc_id, COUNT(DISTINCT ce.chunk_id) AS mention_count,
                       MIN(c.start_line) AS first_line, MIN(c.id) AS first_chunk_id
                FROM chunk_entities ce
                JOIN chunks c ON c.id = ce.chunk_id
                GROUP BY ce.entity_id, c.doc_id
                ORDER BY mention_count DESC, c.doc_id ASC
                """
            ).fetchall()

            entity_docs: dict[int, list[dict[str, Any]]] = defaultdict(list)
            for r in ed_rows:
                eid = int(r["entity_id"])
                did = int(r["doc_id"])
                entity_docs[eid].append(
                    {
                        "doc_id": did,
                        "mention_count": int(r["mention_count"]),
                        "first_line": int(r["first_line"] or 1),
                        "first_chunk_id": int(r["first_chunk_id"]),
                    }
                )

            rel_rows = conn.execute(
                """
                SELECT id, source_entity_id, target_entity_id, relation_type,
                       description, weight, doc_id, chunk_id
                FROM relations
                ORDER BY weight DESC, id ASC
                """
            ).fetchall()

        # Degree calculation on full entity relation graph
        in_deg: Counter[int] = Counter()
        out_deg: Counter[int] = Counter()
        raw_edges_for_comm: list[tuple[int, int, float]] = []
        for r in rel_rows:
            s = int(r["source_entity_id"])
            t = int(r["target_entity_id"])
            out_deg[s] += 1
            in_deg[t] += 1
            raw_edges_for_comm.append((s, t, float(r["weight"] or 1.0)))

        # Filter entities if requested
        ent_candidates: list[dict[str, Any]] = []
        for r in ent_rows:
            eid = int(r["id"])
            etype = str(r["entity_type"] or "CONCEPT")
            if entity_type and etype.upper() != entity_type.upper():
                continue
            linked_docs = entity_docs.get(eid, [])
            if doc_id is not None and not any(d["doc_id"] == doc_id for d in linked_docs):
                continue

            deg_in = in_deg[eid]
            deg_out = out_deg[eid]
            degree = deg_in + deg_out
            chunk_cnt = int(r["chunk_count"] or 0)
            doc_cnt = int(r["doc_count"] or 0)
            # Hotspot gravity combines fan-in/fan-out, cross-document spread, and mentions
            hotspot = round(degree * 1.4 + doc_cnt * 2.2 + math.log1p(chunk_cnt), 3)
            primary_doc_id = linked_docs[0]["doc_id"] if linked_docs else None
            primary_chunk_id = linked_docs[0]["first_chunk_id"] if linked_docs else None
            primary_line = linked_docs[0]["first_line"] if linked_docs else 1

            ent_candidates.append(
                {
                    "entity_id": eid,
                    "name": str(r["name"]),
                    "normalized_name": str(r["normalized_name"]),
                    "entity_type": etype,
                    "description": str(r["description"] or ""),
                    "in_degree": deg_in,
                    "out_degree": deg_out,
                    "degree": degree,
                    "chunk_count": chunk_cnt,
                    "doc_count": doc_cnt,
                    "hotspot": hotspot,
                    "primary_doc_id": primary_doc_id,
                    "primary_chunk_id": primary_chunk_id,
                    "primary_line": primary_line,
                    "doc_ids": [d["doc_id"] for d in linked_docs],
                }
            )

        # Rank by hotspot so truncation (if huge graph) keeps the most important nodes
        total_entity_count = len(ent_candidates)
        ent_candidates.sort(key=lambda e: (-e["hotspot"], -e["degree"], e["entity_id"]))
        truncated = False
        if max_nodes > 0 and len(ent_candidates) > max_nodes:
            ent_candidates = ent_candidates[:max_nodes]
            truncated = True

        kept_eids = {e["entity_id"] for e in ent_candidates}

        # Community detection on kept entity subgraph
        sub_comm_edges = [
            (s, t, w) for (s, t, w) in raw_edges_for_comm if s in kept_eids and t in kept_eids
        ]
        communities = _detect_communities(list(kept_eids), sub_comm_edges)

        nodes: list[dict[str, Any]] = []
        edges: list[dict[str, Any]] = []

        # Build Entity nodes
        for e in ent_candidates:
            eid = e["entity_id"]
            pdoc = doc_by_id.get(e["primary_doc_id"]) if e["primary_doc_id"] is not None else None
            pfolder = (
                rel_info[e["primary_doc_id"]]["folder"]
                if e["primary_doc_id"] in rel_info
                else "."
            )
            nodes.append(
                {
                    "id": f"e:{eid}",
                    "kind": "entity",
                    "entity_id": eid,
                    "label": e["name"],
                    "entity_type": e["entity_type"],
                    "description": e["description"],
                    "community": communities.get(eid, 0),
                    "in_degree": e["in_degree"],
                    "out_degree": e["out_degree"],
                    "degree": e["degree"],
                    "chunk_count": e["chunk_count"],
                    "doc_count": e["doc_count"],
                    "hotspot": e["hotspot"],
                    "primary_doc_id": e["primary_doc_id"],
                    "primary_doc_name": pdoc["file_name"] if pdoc else "",
                    "primary_chunk_id": e["primary_chunk_id"],
                    "primary_line": e["primary_line"],
                    "folder": pfolder,
                    "doc_ids": e["doc_ids"],
                }
            )

        # Aggregate parallel entity-to-entity relations with same (src, tgt, relation_type)
        # while keeping individual evidence chunk IDs so clicking an edge links to file content.
        edge_groups: dict[tuple[int, int, str], dict[str, Any]] = {}
        for r in rel_rows:
            s = int(r["source_entity_id"])
            t = int(r["target_entity_id"])
            if s not in kept_eids or t not in kept_eids:
                continue
            rtype = str(r["relation_type"] or "RELATED_TO")
            if relation_type and rtype.upper() != relation_type.upper():
                continue
            if doc_id is not None and int(r["doc_id"]) != doc_id:
                continue

            key = (s, t, rtype)
            if key not in edge_groups:
                edge_groups[key] = {
                    "id": f"r:{int(r['id'])}",
                    "relation_id": int(r["id"]),
                    "kind": "relation",
                    "source": f"e:{s}",
                    "target": f"e:{t}",
                    "relation_type": rtype,
                    "description": str(r["description"] or ""),
                    "weight": float(r["weight"] or 1.0),
                    "doc_id": int(r["doc_id"]),
                    "chunk_id": int(r["chunk_id"]),
                    "evidence_count": 1,
                    "evidence_chunks": [{"doc_id": int(r["doc_id"]), "chunk_id": int(r["chunk_id"])}],
                }
            else:
                grp = edge_groups[key]
                grp["weight"] = round(grp["weight"] + float(r["weight"] or 1.0), 3)
                grp["evidence_count"] += 1
                if len(grp["evidence_chunks"]) < 10:
                    grp["evidence_chunks"].append(
                        {"doc_id": int(r["doc_id"]), "chunk_id": int(r["chunk_id"])}
                    )
                if not grp["description"] and r["description"]:
                    grp["description"] = str(r["description"])

        edges.extend(edge_groups.values())

        # Optional Document nodes + IN_DOCUMENT edges (for unified Graph & Document City view)
        included_docs = [d for d in docs if doc_id is None or int(d["id"]) == doc_id]
        if include_docs:
            for d in included_docs:
                did = int(d["id"])
                info = rel_info.get(did, {"rel_path": d["file_name"], "folder": "."})
                doc_ent_count = sum(1 for e in ent_candidates if did in e["doc_ids"])
                nodes.append(
                    {
                        "id": f"d:{did}",
                        "kind": "document",
                        "doc_id": did,
                        "label": str(d["file_name"]),
                        "entity_type": "DOCUMENT",
                        "file_ext": str(d["file_ext"]),
                        "file_path": str(d["file_path"]),
                        "rel_path": info["rel_path"],
                        "folder": info["folder"],
                        "file_size": int(d["file_size"]),
                        "chunk_count": int(d["chunk_count"] or 0),
                        "entity_count": doc_ent_count,
                        "degree": doc_ent_count,
                        "in_degree": doc_ent_count,
                        "out_degree": 0,
                        "doc_count": 1,
                        "hotspot": round(doc_ent_count * 1.1 + math.log1p(int(d["chunk_count"] or 0)), 3),
                        "community": -1,
                        "description": f"{info['rel_path']} ({int(d['chunk_count'] or 0)} chunks, {doc_ent_count} entities)",
                    }
                )

            for e in ent_candidates:
                eid = e["entity_id"]
                for link in entity_docs.get(eid, []):
                    did = link["doc_id"]
                    if doc_id is not None and did != doc_id:
                        continue
                    edges.append(
                        {
                            "id": f"de:{did}:{eid}",
                            "kind": "doc_mention",
                            "source": f"d:{did}",
                            "target": f"e:{eid}",
                            "relation_type": "CONTAINS",
                            "description": f"Mentioned in {link['mention_count']} chunk(s)",
                            "weight": float(link["mention_count"]),
                            "doc_id": did,
                            "chunk_id": link["first_chunk_id"],
                            "evidence_count": link["mention_count"],
                        }
                    )

        # Summaries of communities
        comm_members: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for e in ent_candidates:
            cid = communities.get(e["entity_id"], 0)
            comm_members[cid].append(e)

        community_summaries = []
        for cid, members in sorted(comm_members.items(), key=lambda kv: kv[0]):
            top_members = sorted(members, key=lambda m: (-m["hotspot"], m["name"]))[:5]
            top_label = top_members[0]["name"] if top_members else f"Cluster {cid + 1}"
            community_summaries.append(
                {
                    "id": cid,
                    "label": top_label,
                    "size": len(members),
                    "top_entities": [m["name"] for m in top_members],
                }
            )

        return {
            "nodes": nodes,
            "edges": edges,
            "communities": community_summaries,
            "documents": [
                {
                    "id": int(d["id"]),
                    "file_name": str(d["file_name"]),
                    "file_ext": str(d["file_ext"]),
                    "rel_path": rel_info.get(int(d["id"]), {}).get("rel_path", d["file_name"]),
                    "folder": rel_info.get(int(d["id"]), {}).get("folder", "."),
                    "chunk_count": int(d["chunk_count"] or 0),
                }
                for d in docs
            ],
            "truncated": truncated,
            "total_entities": total_entity_count,
            "returned_entities": len(ent_candidates),
        }

    def get_entity_detail(self, entity_id: int) -> dict[str, Any] | None:
        """Full details for an entity: metadata, incoming/outgoing relations, and exact linked file chunks."""
        with self._connect() as conn:
            ent = conn.execute(
                "SELECT id, name, normalized_name, entity_type, description FROM entities WHERE id = ?",
                (entity_id,),
            ).fetchone()
            if ent is None:
                return None

            out_rows = conn.execute(
                """
                SELECT r.id, r.relation_type, r.description, r.weight, r.doc_id, r.chunk_id,
                       et.id AS target_id, et.name AS target_name, et.entity_type AS target_type,
                       d.file_name, c.position_label, c.start_line, c.end_line
                FROM relations r
                JOIN entities et ON et.id = r.target_entity_id
                JOIN documents d ON d.id = r.doc_id
                JOIN chunks c ON c.id = r.chunk_id
                WHERE r.source_entity_id = ?
                ORDER BY r.weight DESC, r.id ASC
                """,
                (entity_id,),
            ).fetchall()

            in_rows = conn.execute(
                """
                SELECT r.id, r.relation_type, r.description, r.weight, r.doc_id, r.chunk_id,
                       es.id AS source_id, es.name AS source_name, es.entity_type AS source_type,
                       d.file_name, c.position_label, c.start_line, c.end_line
                FROM relations r
                JOIN entities es ON es.id = r.source_entity_id
                JOIN documents d ON d.id = r.doc_id
                JOIN chunks c ON c.id = r.chunk_id
                WHERE r.target_entity_id = ?
                ORDER BY r.weight DESC, r.id ASC
                """,
                (entity_id,),
            ).fetchall()

            occ_rows = conn.execute(
                """
                SELECT c.id AS chunk_id, c.doc_id, c.chunk_index, c.content,
                       c.section_title, c.page_or_sheet, c.start_line, c.end_line,
                       c.char_start, c.char_end, c.position_label,
                       d.file_name, d.file_path, d.file_ext
                FROM chunk_entities ce
                JOIN chunks c ON c.id = ce.chunk_id
                JOIN documents d ON d.id = c.doc_id
                WHERE ce.entity_id = ?
                ORDER BY d.file_name ASC, c.chunk_index ASC
                """,
                (entity_id,),
            ).fetchall()

        doc_ids = sorted({int(r["doc_id"]) for r in occ_rows})
        return {
            "id": int(ent["id"]),
            "node_id": f"e:{int(ent['id'])}",
            "name": str(ent["name"]),
            "normalized_name": str(ent["normalized_name"]),
            "entity_type": str(ent["entity_type"]),
            "description": str(ent["description"] or ""),
            "metrics": {
                "in_degree": len(in_rows),
                "out_degree": len(out_rows),
                "degree": len(in_rows) + len(out_rows),
                "chunk_count": len(occ_rows),
                "doc_count": len(doc_ids),
            },
            "outgoing": [
                {
                    "relation_id": int(r["id"]),
                    "relation_type": str(r["relation_type"]),
                    "description": str(r["description"] or ""),
                    "weight": float(r["weight"] or 1.0),
                    "target_id": int(r["target_id"]),
                    "target_node_id": f"e:{int(r['target_id'])}",
                    "target_name": str(r["target_name"]),
                    "target_type": str(r["target_type"]),
                    "doc_id": int(r["doc_id"]),
                    "file_name": str(r["file_name"]),
                    "chunk_id": int(r["chunk_id"]),
                    "position_label": str(r["position_label"]),
                    "start_line": int(r["start_line"]),
                    "end_line": int(r["end_line"]),
                }
                for r in out_rows
            ],
            "incoming": [
                {
                    "relation_id": int(r["id"]),
                    "relation_type": str(r["relation_type"]),
                    "description": str(r["description"] or ""),
                    "weight": float(r["weight"] or 1.0),
                    "source_id": int(r["source_id"]),
                    "source_node_id": f"e:{int(r['source_id'])}",
                    "source_name": str(r["source_name"]),
                    "source_type": str(r["source_type"]),
                    "doc_id": int(r["doc_id"]),
                    "file_name": str(r["file_name"]),
                    "chunk_id": int(r["chunk_id"]),
                    "position_label": str(r["position_label"]),
                    "start_line": int(r["start_line"]),
                    "end_line": int(r["end_line"]),
                }
                for r in in_rows
            ],
            "occurrences": [
                {
                    "chunk_id": int(r["chunk_id"]),
                    "doc_id": int(r["doc_id"]),
                    "chunk_index": int(r["chunk_index"]),
                    "file_name": str(r["file_name"]),
                    "file_path": str(r["file_path"]),
                    "file_ext": str(r["file_ext"]),
                    "section_title": str(r["section_title"] or ""),
                    "page_or_sheet": str(r["page_or_sheet"] or ""),
                    "start_line": int(r["start_line"]),
                    "end_line": int(r["end_line"]),
                    "char_start": int(r["char_start"]),
                    "char_end": int(r["char_end"]),
                    "position_label": str(r["position_label"]),
                    "excerpt": str(r["content"])[:420],
                }
                for r in occ_rows
            ],
        }

    def expand_entity(
        self,
        entity_id: int,
        *,
        hops: int = 1,
        direction: str = "both",
        limit: int = 120,
    ) -> dict[str, Any]:
        """Expand k-hop neighborhood around an entity (matching CBM Lens depth/direction expansion)."""
        hops = max(1, min(3, int(hops)))
        direction = direction if direction in ("both", "in", "out") else "both"

        with self._connect() as conn:
            exists = conn.execute("SELECT id FROM entities WHERE id = ?", (entity_id,)).fetchone()
            if exists is None:
                return {"seed": f"e:{entity_id}", "node_ids": [], "edge_ids": [], "depths": {}}

            visited: dict[int, int] = {entity_id: 0}
            frontier: set[int] = {entity_id}
            edge_ids: set[str] = set()

            for depth in range(1, hops + 1):
                if not frontier:
                    break
                placeholders = ",".join("?" for _ in frontier)
                f_list = list(frontier)
                if direction == "out":
                    sql = f"SELECT id, source_entity_id, target_entity_id FROM relations WHERE source_entity_id IN ({placeholders}) LIMIT ?"
                    params: list[Any] = f_list + [limit]
                elif direction == "in":
                    sql = f"SELECT id, source_entity_id, target_entity_id FROM relations WHERE target_entity_id IN ({placeholders}) LIMIT ?"
                    params = f_list + [limit]
                else:
                    sql = (
                        f"SELECT id, source_entity_id, target_entity_id FROM relations "
                        f"WHERE source_entity_id IN ({placeholders}) OR target_entity_id IN ({placeholders}) LIMIT ?"
                    )
                    params = f_list + f_list + [limit]

                rows = conn.execute(sql, params).fetchall()
                next_frontier: set[int] = set()
                for r in rows:
                    s = int(r["source_entity_id"])
                    t = int(r["target_entity_id"])
                    edge_ids.add(f"r:{int(r['id'])}")
                    for nid in (s, t):
                        if nid not in visited:
                            visited[nid] = depth
                            next_frontier.add(nid)
                frontier = next_frontier

        return {
            "seed": f"e:{entity_id}",
            "hops": hops,
            "direction": direction,
            "node_ids": [f"e:{nid}" for nid in visited],
            "edge_ids": sorted(edge_ids),
            "depths": {f"e:{nid}": d for nid, d in visited.items()},
        }

    def _load_document_graph_rows(
        self, doc_id: int
    ) -> tuple[sqlite3.Row, list[sqlite3.Row], list[sqlite3.Row], list[sqlite3.Row]] | None:
        with self._connect() as conn:
            doc = conn.execute(
                """
                SELECT id, file_path, file_name, file_ext, file_hash,
                       file_size, mtime, temp_md_path, indexed_at
                FROM documents WHERE id = ?
                """,
                (doc_id,),
            ).fetchone()
            if doc is None:
                return None

            chunk_rows = conn.execute(
                """
                SELECT id, chunk_index, content, section_title, page_or_sheet,
                       start_line, end_line, char_start, char_end, position_label
                FROM chunks
                WHERE doc_id = ?
                ORDER BY chunk_index ASC
                """,
                (doc_id,),
            ).fetchall()

            ent_rows = conn.execute(
                """
                SELECT e.id, e.name, e.entity_type, e.description,
                       GROUP_CONCAT(DISTINCT ce.chunk_id) AS chunk_ids,
                       MIN(c.start_line) AS first_line,
                       COUNT(DISTINCT ce.chunk_id) AS mention_count
                FROM chunk_entities ce
                JOIN chunks c ON c.id = ce.chunk_id
                JOIN entities e ON e.id = ce.entity_id
                WHERE c.doc_id = ?
                GROUP BY e.id
                ORDER BY mention_count DESC, e.name ASC
                """,
                (doc_id,),
            ).fetchall()

            rel_rows = conn.execute(
                """
                SELECT r.id, r.relation_type, r.description, r.chunk_id,
                       es.id AS source_id, es.name AS source_name,
                       et.id AS target_id, et.name AS target_name
                FROM relations r
                JOIN entities es ON es.id = r.source_entity_id
                JOIN entities et ON et.id = r.target_entity_id
                WHERE r.doc_id = ?
                ORDER BY r.chunk_id ASC, r.id ASC
                """,
                (doc_id,),
            ).fetchall()
        return doc, chunk_rows, ent_rows, rel_rows

    @staticmethod
    def _format_doc_graph_context(
        doc: sqlite3.Row,
        chunk_rows: list[sqlite3.Row],
        ent_rows: list[sqlite3.Row],
        rel_rows: list[sqlite3.Row],
    ) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        temp_md_path = Path(str(doc["temp_md_path"])) if doc["temp_md_path"] else None
        source_path = Path(str(doc["file_path"]))
        file_ext = str(doc["file_ext"] or "").lower()

        doc_meta = {
            "id": int(doc["id"]),
            "node_id": f"d:{int(doc['id'])}",
            "file_name": str(doc["file_name"]),
            "file_path": str(doc["file_path"]),
            "file_ext": file_ext,
            "file_hash": str(doc["file_hash"]),
            "file_size": int(doc["file_size"]),
            "temp_md_path": str(doc["temp_md_path"]),
            "indexed_at": str(doc["indexed_at"]),
            "source_exists": source_path.is_file(),
            "temp_md_exists": bool(temp_md_path and temp_md_path.is_file()),
        }

        chunks_out = [
            {
                "chunk_id": int(r["id"]),
                "chunk_index": int(r["chunk_index"]),
                "section_title": str(r["section_title"] or ""),
                "page_or_sheet": str(r["page_or_sheet"] or ""),
                "start_line": int(r["start_line"]),
                "end_line": int(r["end_line"]),
                "char_start": int(r["char_start"]),
                "char_end": int(r["char_end"]),
                "position_label": str(r["position_label"]),
                "content": str(r["content"]),
            }
            for r in chunk_rows
        ]

        entities_out = [
            {
                "id": int(r["id"]),
                "node_id": f"e:{int(r['id'])}",
                "name": str(r["name"]),
                "entity_type": str(r["entity_type"]),
                "description": str(r["description"] or ""),
                "mention_count": int(r["mention_count"]),
                "first_line": int(r["first_line"] or 1),
                "chunk_ids": [int(x) for x in str(r["chunk_ids"] or "").split(",") if x],
            }
            for r in ent_rows
        ]

        relations_out = [
            {
                "relation_id": int(r["id"]),
                "source_id": int(r["source_id"]),
                "source_name": str(r["source_name"]),
                "relation_type": str(r["relation_type"]),
                "target_id": int(r["target_id"]),
                "target_name": str(r["target_name"]),
                "description": str(r["description"] or ""),
                "chunk_id": int(r["chunk_id"]),
            }
            for r in rel_rows
        ]
        return doc_meta, chunks_out, entities_out, relations_out

    def get_document_original(self, doc_id: int) -> dict[str, Any] | None:
        """Load original source file content directly from disk (without loading `.temp` Markdown)."""
        loaded = self._load_document_graph_rows(doc_id)
        if loaded is None:
            return None
        doc, chunk_rows, ent_rows, rel_rows = loaded
        doc_meta, chunks_out, entities_out, relations_out = self._format_doc_graph_context(
            doc, chunk_rows, ent_rows, rel_rows
        )
        source_path = Path(str(doc["file_path"]))
        original_payload = read_original_document(source_path, doc_id=doc_id)
        return {
            "document": doc_meta,
            "original": original_payload,
            "chunks": chunks_out,
            "entities": entities_out,
            "relations": relations_out,
        }

    def get_document_content(
        self, doc_id: int, *, include_content: bool = True
    ) -> dict[str, Any] | None:
        """Load converted Markdown / fallback content + chunk spans + linked entities for the Lens file reader."""
        loaded = self._load_document_graph_rows(doc_id)
        if loaded is None:
            return None
        doc, chunk_rows, ent_rows, rel_rows = loaded
        doc_meta, chunks_out, entities_out, relations_out = self._format_doc_graph_context(
            doc, chunk_rows, ent_rows, rel_rows
        )

        if not include_content:
            return {
                "document": doc_meta,
                "content": "",
                "content_source": "metadata_only",
                "line_map_exact": False,
                "total_lines": 0,
                "chunks": chunks_out,
                "entities": entities_out,
                "relations": relations_out,
            }

        temp_md_path = Path(str(doc["temp_md_path"])) if doc["temp_md_path"] else None
        source_path = Path(str(doc["file_path"]))
        file_ext = str(doc["file_ext"] or "").lower()

        content = ""
        content_source = "chunks_reconstructed"
        line_map_exact = False

        if temp_md_path is not None and temp_md_path.is_file():
            try:
                content = temp_md_path.read_text(encoding="utf-8", errors="replace")
                content_source = "temp_md"
                line_map_exact = True
            except OSError:
                content = ""

        if not content and source_path.is_file() and file_ext in _TEXT_LIKE_EXTS:
            try:
                content = source_path.read_text(encoding="utf-8", errors="replace")
                content_source = "source_file"
                line_map_exact = True
            except OSError:
                content = ""

        if not content and chunk_rows:
            # Reconstruct readable content directly from DB chunks while recalculating exact line ranges
            rebuilt_parts: list[str] = []
            rebuilt_chunks: list[dict[str, Any]] = []
            cur_line = 1
            for r in chunk_rows:
                text = str(r["content"])
                line_cnt = text.count("\n") + 1
                start_l = cur_line
                end_l = cur_line + line_cnt - 1
                rebuilt_parts.append(text)
                cur_line = end_l + 2  # separated by blank line
                rebuilt_chunks.append(
                    {
                        "chunk_id": int(r["id"]),
                        "chunk_index": int(r["chunk_index"]),
                        "section_title": str(r["section_title"] or ""),
                        "page_or_sheet": str(r["page_or_sheet"] or ""),
                        "start_line": start_l,
                        "end_line": end_l,
                        "orig_start_line": int(r["start_line"]),
                        "orig_end_line": int(r["end_line"]),
                        "char_start": int(r["char_start"]),
                        "char_end": int(r["char_end"]),
                        "position_label": str(r["position_label"]),
                        "content": text,
                    }
                )
            content = "\n\n".join(rebuilt_parts)
            content_source = "chunks_reconstructed"
            chunks_out = rebuilt_chunks

        return {
            "document": doc_meta,
            "content": content,
            "content_source": content_source,
            "line_map_exact": line_map_exact,
            "total_lines": content.count("\n") + 1 if content else 0,
            "chunks": chunks_out,
            "entities": entities_out,
            "relations": relations_out,
        }

    def get_raw_document_path(self, doc_id: int) -> tuple[Path, str] | None:
        """Safely resolve the original source path ONLY for an indexed document ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT file_path, file_name FROM documents WHERE id = ?",
                (doc_id,),
            ).fetchone()
        if row is None:
            return None
        path = Path(str(row["file_path"])).resolve()
        if not path.is_file():
            return None
        return path, str(row["file_name"])

    def get_chunk_detail(self, chunk_id: int, window: int = 1) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT c.id AS chunk_id, c.doc_id, c.chunk_index, c.content,
                       c.section_title, c.page_or_sheet, c.start_line, c.end_line,
                       c.char_start, c.char_end, c.position_label,
                       d.file_path, d.file_name, d.file_ext, d.temp_md_path
                FROM chunks c
                JOIN documents d ON d.id = c.doc_id
                WHERE c.id = ?
                """,
                (chunk_id,),
            ).fetchone()
            if row is None:
                return None

            base = dict(row)
            neighbors = conn.execute(
                """
                SELECT id AS chunk_id, chunk_index, content, position_label,
                       start_line, end_line, page_or_sheet, section_title
                FROM chunks
                WHERE doc_id = ? AND chunk_index BETWEEN ? AND ?
                ORDER BY chunk_index ASC
                """,
                (base["doc_id"], base["chunk_index"] - window, base["chunk_index"] + window),
            ).fetchall()

            ents = conn.execute(
                """
                SELECT e.id, e.name, e.entity_type, e.description
                FROM chunk_entities ce
                JOIN entities e ON e.id = ce.entity_id
                WHERE ce.chunk_id = ?
                ORDER BY e.name ASC
                """,
                (chunk_id,),
            ).fetchall()

            rels = conn.execute(
                """
                SELECT r.id, r.relation_type, r.description,
                       es.id AS source_id, es.name AS source_name,
                       et.id AS target_id, et.name AS target_name
                FROM relations r
                JOIN entities es ON es.id = r.source_entity_id
                JOIN entities et ON et.id = r.target_entity_id
                WHERE r.chunk_id = ?
                """,
                (chunk_id,),
            ).fetchall()

        base["neighbor_chunks"] = [dict(r) for r in neighbors]
        base["entities"] = [
            {
                "id": int(r["id"]),
                "node_id": f"e:{int(r['id'])}",
                "name": str(r["name"]),
                "entity_type": str(r["entity_type"]),
                "description": str(r["description"] or ""),
            }
            for r in ents
        ]
        base["relations"] = [dict(r) for r in rels]
        return base

    def get_architecture(self) -> dict[str, Any]:
        """Compute Architecture & Diagnostics view: hotspots, communities, cross-doc bridges, distributions."""
        graph = self.get_graph(include_docs=False, max_nodes=0)
        entity_nodes = graph["nodes"]

        hotspots = sorted(entity_nodes, key=lambda n: (-n["hotspot"], -n["degree"]))[:20]

        # Cross-document shared entities matrix
        doc_entities: dict[int, set[int]] = defaultdict(set)
        ent_name_by_id: dict[int, str] = {}
        for n in entity_nodes:
            eid = int(n["entity_id"])
            ent_name_by_id[eid] = str(n["label"])
            for did in n.get("doc_ids", []):
                doc_entities[int(did)].add(eid)

        docs = self.list_documents()
        doc_by_id = {int(d["id"]): d for d in docs}
        bridges: list[dict[str, Any]] = []
        doc_ids = sorted(doc_by_id.keys())
        for i in range(len(doc_ids)):
            for j in range(i + 1, len(doc_ids)):
                d1, d2 = doc_ids[i], doc_ids[j]
                shared = doc_entities[d1] & doc_entities[d2]
                if shared:
                    bridges.append(
                        {
                            "source_doc_id": d1,
                            "source_file_name": doc_by_id[d1]["file_name"],
                            "target_doc_id": d2,
                            "target_file_name": doc_by_id[d2]["file_name"],
                            "shared_count": len(shared),
                            "shared_entities": [ent_name_by_id[eid] for eid in sorted(shared)[:12]],
                        }
                    )
        bridges.sort(key=lambda b: (-b["shared_count"], b["source_file_name"], b["target_file_name"]))

        # Cross-document hub entities (mentioned in >= 2 docs)
        cross_doc_entities = [n for n in entity_nodes if n["doc_count"] >= 2]
        cross_doc_entities.sort(key=lambda n: (-n["doc_count"], -n["hotspot"]))

        meta = self.get_meta()
        return {
            "meta": meta,
            "hotspots": hotspots,
            "cross_doc_entities": cross_doc_entities[:25],
            "doc_bridges": bridges[:40],
            "communities": graph["communities"][:24],
            "documents": docs,
        }

    def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        mode: str = "lexical",
        synthesize: bool = False,
    ) -> dict[str, Any]:
        """Run fast local FTS5 + KG search (default) or full Hybrid Search (with optional LLM answer)."""
        q = (query or "").strip()
        if not q:
            return {"query": "", "answer": "", "hits": [], "matched_entities": [], "graph_context": []}

        top_k = max(1, min(30, int(top_k)))

        if mode == "hybrid" or synthesize:
            with KnowledgeGraphStore(self.db_path, embedding_dim=self.config.embedding.dimension) as store:
                self.config.embedding.dimension = store.embedding_dim
                emb = EmbeddingClient(self.config.embedding)
                llm = LLMClient(self.config.llm) if synthesize else None
                try:
                    engine = HybridSearchEngine(
                        store=store,
                        embedding_client=emb,
                        llm_client=llm,
                        config=self.config.search,
                    )
                    res = engine.search(query=q, top_k=top_k, synthesize_answer=synthesize)
                    # Enrich hits with doc_id for instant Lens navigation
                    chunk_ids = [h.chunk_id for h in res.hits]
                    chunks_map = store.get_chunks_by_ids(chunk_ids)
                    hits_out = []
                    for h in res.hits:
                        cinfo = chunks_map.get(h.chunk_id, {})
                        hits_out.append(
                            {
                                "chunk_id": h.chunk_id,
                                "doc_id": int(cinfo.get("doc_id", h.doc_id)),
                                "file_path": h.file_path,
                                "file_name": h.file_name,
                                "section_title": h.section_title,
                                "page_or_sheet": h.page_or_sheet,
                                "start_line": h.start_line,
                                "end_line": h.end_line,
                                "position_label": h.position_label,
                                "content": h.content,
                                "score": round(h.score, 6),
                                "signals": {
                                    "vector_rank": h.vector_rank,
                                    "fts_rank": h.fts_rank,
                                    "graph_rank": h.graph_rank,
                                    "matched_entities": h.matched_entities,
                                },
                            }
                        )
                    matched_eids = store.search_entities_by_text(q, limit=12)
                    return {
                        "query": q,
                        "mode": "hybrid",
                        "answer": res.answer if synthesize else "",
                        "hits": hits_out,
                        "matched_entity_ids": [f"e:{eid}" for eid in matched_eids],
                        "graph_context": res.graph_context,
                    }
                finally:
                    emb.close()
                    if llm is not None:
                        llm.close()

        # Instant offline lexical (FTS5) + KG traversal search (zero network latency)
        with KnowledgeGraphStore(self.db_path, embedding_dim=self.config.embedding.dimension) as store:
            fts_hits = store.search_fts_chunks(q, top_k=top_k * 2)
            seed_eids = store.search_entities_by_text(q, limit=10)
            graph_res = store.expand_graph(seed_eids, hops=1, max_triples=20)
            kg_chunk_scores: dict[int, float] = graph_res["chunk_scores"]
            kg_chunk_entities: dict[int, list[str]] = graph_res["chunk_entity_names"]

            rrf_k = 60
            scores: dict[int, float] = defaultdict(float)
            fts_ranks: dict[int, int] = {}
            kg_ranks: dict[int, int] = {}

            for rank, (cid, _bm25) in enumerate(fts_hits, start=1):
                fts_ranks[cid] = rank
                scores[cid] += 0.65 / (rrf_k + rank)

            sorted_kg = sorted(kg_chunk_scores.items(), key=lambda kv: kv[1], reverse=True)
            for rank, (cid, _sc) in enumerate(sorted_kg[: top_k * 2], start=1):
                kg_ranks[cid] = rank
                scores[cid] += 0.35 / (rrf_k + rank)

            ranked_cids = [
                cid for cid, _ in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
            ]
            chunks_map = store.get_chunks_by_ids(ranked_cids)

            hits_out = []
            for cid in ranked_cids:
                c = chunks_map.get(cid)
                if not c:
                    continue
                hits_out.append(
                    {
                        "chunk_id": cid,
                        "doc_id": int(c["doc_id"]),
                        "file_path": str(c["file_path"]),
                        "file_name": str(c["file_name"]),
                        "section_title": str(c["section_title"]),
                        "page_or_sheet": str(c["page_or_sheet"]),
                        "start_line": int(c["start_line"]),
                        "end_line": int(c["end_line"]),
                        "position_label": str(c["position_label"]),
                        "content": str(c["content"]),
                        "score": round(scores[cid], 6),
                        "signals": {
                            "vector_rank": None,
                            "fts_rank": fts_ranks.get(cid),
                            "graph_rank": kg_ranks.get(cid),
                            "matched_entities": kg_chunk_entities.get(cid, []),
                        },
                    }
                )

            return {
                "query": q,
                "mode": "lexical",
                "answer": "",
                "hits": hits_out,
                "matched_entity_ids": [f"e:{eid}" for eid in seed_eids],
                "matched_entities": graph_res["entities"][:15],
                "graph_context": graph_res["triples"],
            }
