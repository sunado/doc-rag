"""SQLite + sqlite-vec + FTS5 Knowledge Graph store."""

from __future__ import annotations

import datetime as dt
import math
import re
import sqlite3
import struct
from pathlib import Path
from typing import Any

import sqlite_vec

from doc_rag.kg.languages import get_all_fts_stopwords
from doc_rag.models import ChunkRecord, EntityItem, RelationItem

SCHEMA_VERSION = "1"
# Keep contiguous Kanji/Katakana runs intact while splitting on Hiragana particles and punctuation
_FTS_TOKEN_RE = re.compile(
    r"[A-Za-z0-9_]+|[\u30a0-\u30ff\u30fc\u4e00-\u9fff\u3005]+|[\u3040-\u309f]+"
)
_ASCII_WORD_CHAR_RE = re.compile(r"[A-Za-z0-9_]")
_FTS_STOPWORDS = get_all_fts_stopwords()


def serialize_f32(vector: list[float]) -> bytes:
    """Pack float list to little-endian float32 bytes for sqlite-vec."""
    return struct.pack(f"<{len(vector)}f", *vector)


def _format_fts_term(tok: str) -> str:
    # Prefix-match multi-char CJK/Katakana tokens so unspaced Japanese prose & compounds match in FTS5
    if not tok.isascii() and len(tok) >= 2:
        return f'"{tok}"*'
    return f'"{tok}"'


def _is_pure_hiragana(tok: str) -> bool:
    return bool(tok) and all("\u3040" <= ch <= "\u309f" for ch in tok)


def _safe_fts_query(query: str) -> str:
    tokens = _FTS_TOKEN_RE.findall(query)
    if not tokens:
        return ""
    # Deduplicate while preserving order, stripping configured language stopwords, pure-Hiragana
    # grammatical runs, and 1-char tokens when multi-char content tokens are present.
    seen_filtered: set[str] = set()
    filtered: list[str] = []
    seen_all: set[str] = set()
    all_unique: list[str] = []
    for tok in tokens:
        low = tok.lower()
        term = _format_fts_term(tok)
        if low not in seen_all:
            seen_all.add(low)
            all_unique.append(term)
        if len(low) < 2 or _is_pure_hiragana(low) or low in _FTS_STOPWORDS:
            continue
        if low not in seen_filtered:
            seen_filtered.add(low)
            filtered.append(term)
    chosen = filtered if filtered else all_unique
    return " OR ".join(chosen[:16])


class KnowledgeGraphStore:
    """Single-file SQLite Knowledge Graph database with `sqlite-vec` vector indexes and FTS5."""

    def __init__(self, db_path: Path, embedding_dim: int = 768) -> None:
        self.db_path = db_path.expanduser().resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.embedding_dim = embedding_dim
        self.conn = self._connect()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA temp_store = MEMORY;")
        try:
            conn.execute("PRAGMA mmap_size = 268435456;")
        except sqlite3.DatabaseError:
            pass
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
        return conn

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "KnowledgeGraphStore":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _init_schema(self) -> None:
        with self.conn:
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            row = self.conn.execute("SELECT value FROM meta WHERE key = 'embedding_dim'").fetchone()
            if row is not None:
                stored_dim = int(row["value"])
                if stored_dim != self.embedding_dim:
                    # Adopt existing DB dimension so querying an existing index never mismatches
                    self.embedding_dim = stored_dim
            else:
                self.conn.execute(
                    "INSERT INTO meta(key, value) VALUES ('embedding_dim', ?)",
                    (str(self.embedding_dim),),
                )
                self.conn.execute(
                    "INSERT OR REPLACE INTO meta(key, value) VALUES ('schema_version', ?)",
                    (SCHEMA_VERSION,),
                )

            self.conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    file_path TEXT UNIQUE NOT NULL,
                    file_name TEXT NOT NULL,
                    file_ext TEXT NOT NULL,
                    file_hash TEXT NOT NULL,
                    file_size INTEGER NOT NULL,
                    mtime REAL NOT NULL,
                    temp_md_path TEXT NOT NULL,
                    indexed_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    section_title TEXT NOT NULL DEFAULT '',
                    page_or_sheet TEXT NOT NULL DEFAULT '',
                    start_line INTEGER NOT NULL,
                    end_line INTEGER NOT NULL,
                    char_start INTEGER NOT NULL,
                    char_end INTEGER NOT NULL,
                    position_label TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id);

                CREATE TABLE IF NOT EXISTS entities (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    normalized_name TEXT UNIQUE NOT NULL,
                    entity_type TEXT NOT NULL DEFAULT 'CONCEPT',
                    description TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_entities_norm ON entities(normalized_name);

                CREATE TABLE IF NOT EXISTS chunk_entities (
                    chunk_id INTEGER NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
                    entity_id INTEGER NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
                    PRIMARY KEY (chunk_id, entity_id)
                );
                CREATE INDEX IF NOT EXISTS idx_chunk_entities_entity ON chunk_entities(entity_id);

                CREATE TABLE IF NOT EXISTS relations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_entity_id INTEGER NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
                    target_entity_id INTEGER NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
                    relation_type TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    weight REAL NOT NULL DEFAULT 1.0,
                    doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    chunk_id INTEGER NOT NULL REFERENCES chunks(id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_relations_src ON relations(source_entity_id);
                CREATE INDEX IF NOT EXISTS idx_relations_tgt ON relations(target_entity_id);
                CREATE INDEX IF NOT EXISTS idx_relations_doc ON relations(doc_id);
                """
            )

            self.conn.execute(
                f"""
                CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks
                USING vec0(embedding float[{self.embedding_dim}])
                """
            )
            self.conn.execute(
                f"""
                CREATE VIRTUAL TABLE IF NOT EXISTS vec_entities
                USING vec0(embedding float[{self.embedding_dim}])
                """
            )
            self.conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS fts_chunks
                USING fts5(content, section_title, file_name, position_label)
                """
            )
            self.conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS fts_entities
                USING fts5(name, normalized_name, description)
                """
            )
            # Auto-backfill fts_entities for existing databases without requiring re-indexing
            ent_cnt = int(self.conn.execute("SELECT COUNT(*) FROM entities").fetchone()[0])
            if ent_cnt > 0:
                fts_ent_cnt = int(self.conn.execute("SELECT COUNT(*) FROM fts_entities").fetchone()[0])
                if fts_ent_cnt == 0:
                    self.conn.execute(
                        """
                        INSERT INTO fts_entities(rowid, name, normalized_name, description)
                        SELECT id, name, normalized_name, description FROM entities
                        """
                    )

    def vec_version(self) -> str:
        row = self.conn.execute("SELECT vec_version() AS v").fetchone()
        return str(row["v"]) if row else "unknown"

    def get_document_hashes(self) -> dict[str, str]:
        """Return `{file_path: sha256_hash}` for all currently indexed documents."""
        rows = self.conn.execute("SELECT file_path, file_hash FROM documents").fetchall()
        return {str(r["file_path"]): str(r["file_hash"]) for r in rows}

    def list_documents(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT d.id, d.file_path, d.file_name, d.file_ext, d.file_hash,
                   d.file_size, d.temp_md_path, d.indexed_at,
                   COUNT(c.id) AS chunk_count
            FROM documents d
            LEFT JOIN chunks c ON c.doc_id = d.id
            GROUP BY d.id
            ORDER BY d.file_path
            """
        ).fetchall()
        return [dict(r) for r in rows]

    def set_meta(self, key: str, value: str) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
                (key, value),
            )

    def get_meta_value(self, key: str, default: str = "") -> str:
        row = self.conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row is not None else default

    def get_stats(self) -> dict[str, Any]:
        counts = {}
        for table in ("documents", "chunks", "entities", "relations"):
            row = self.conn.execute(f"SELECT COUNT(*) AS cnt FROM {table}").fetchone()
            counts[table] = int(row["cnt"]) if row else 0
        counts["db_path"] = str(self.db_path)
        counts["embedding_dim"] = self.embedding_dim
        counts["embedding_provider"] = self.get_meta_value("embedding_provider", "unknown")
        counts["embedding_model"] = self.get_meta_value("embedding_model", "unknown")
        counts["sqlite_vec_version"] = self.vec_version()
        return counts

    def _prune_orphan_entities_in_tx(self) -> int:
        """Delete entities (and their vec/FTS rows) no longer referenced by any chunk or relation."""
        orphan_rows = self.conn.execute(
            """
            SELECT e.id
            FROM entities e
            LEFT JOIN chunk_entities ce ON ce.entity_id = e.id
            LEFT JOIN relations rs ON rs.source_entity_id = e.id
            LEFT JOIN relations rt ON rt.target_entity_id = e.id
            WHERE ce.entity_id IS NULL AND rs.id IS NULL AND rt.id IS NULL
            """
        ).fetchall()
        for row in orphan_rows:
            eid = int(row["id"])
            self.conn.execute("DELETE FROM vec_entities WHERE rowid = ?", (eid,))
            self.conn.execute("DELETE FROM fts_entities WHERE rowid = ?", (eid,))
            self.conn.execute("DELETE FROM entities WHERE id = ?", (eid,))
        return len(orphan_rows)

    def _delete_document_in_tx(self, doc_id: int) -> None:
        chunk_rows = self.conn.execute("SELECT id FROM chunks WHERE doc_id = ?", (doc_id,)).fetchall()
        chunk_ids = [int(r["id"]) for r in chunk_rows]
        for cid in chunk_ids:
            self.conn.execute("DELETE FROM vec_chunks WHERE rowid = ?", (cid,))
            self.conn.execute("DELETE FROM fts_chunks WHERE rowid = ?", (cid,))

        self.conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
        self.conn.execute("DELETE FROM meta WHERE key = ?", (f"link_fp:{doc_id}",))
        rem_linked = self.conn.execute(
            "SELECT 1 FROM meta WHERE key LIKE 'link_fp:%' LIMIT 1"
        ).fetchone()
        if rem_linked is None:
            self.conn.execute(
                "DELETE FROM meta WHERE key IN ('kg_linker_backend', 'kg_linker_model')"
            )
        self._prune_orphan_entities_in_tx()

    def delete_document_by_path(self, file_path: str) -> bool:
        row = self.conn.execute("SELECT id FROM documents WHERE file_path = ?", (file_path,)).fetchone()
        if row is None:
            return False
        with self.conn:
            self._delete_document_in_tx(int(row["id"]))
        return True

    def upsert_document(
        self,
        *,
        file_path: str,
        file_name: str,
        file_ext: str,
        file_hash: str,
        file_size: int,
        mtime: float,
        temp_md_path: str,
        chunks: list[ChunkRecord],
        chunk_embeddings: list[list[float]],
        chunk_entities: list[list[EntityItem]],
        chunk_relations: list[list[RelationItem]],
        entity_embeddings: dict[str, list[float]],
    ) -> int:
        """Atomically replace a document's chunks, vectors, FTS entries, and KG subgraph."""
        now_iso = dt.datetime.now(dt.timezone.utc).isoformat()

        with self.conn:
            existing = self.conn.execute(
                "SELECT id FROM documents WHERE file_path = ?", (file_path,)
            ).fetchone()
            if existing is not None:
                self._delete_document_in_tx(int(existing["id"]))

            cur = self.conn.execute(
                """
                INSERT INTO documents(
                    file_path, file_name, file_ext, file_hash,
                    file_size, mtime, temp_md_path, indexed_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (file_path, file_name, file_ext, file_hash, file_size, mtime, temp_md_path, now_iso),
            )
            doc_id = int(cur.lastrowid)

            # Helper to upsert an entity and its vector
            entity_id_cache: dict[str, int] = {}

            def _ensure_entity(ent: EntityItem) -> int:
                norm = ent.normalized_name
                if norm in entity_id_cache:
                    return entity_id_cache[norm]

                row = self.conn.execute(
                    "SELECT id, name, description FROM entities WHERE normalized_name = ?",
                    (norm,),
                ).fetchone()
                if row is not None:
                    eid = int(row["id"])
                    if ent.description and not row["description"]:
                        self.conn.execute(
                            "UPDATE entities SET description = ? WHERE id = ?",
                            (ent.description, eid),
                        )
                        self.conn.execute("DELETE FROM fts_entities WHERE rowid = ?", (eid,))
                        self.conn.execute(
                            "INSERT INTO fts_entities(rowid, name, normalized_name, description) VALUES (?, ?, ?, ?)",
                            (eid, str(row["name"]), norm, ent.description),
                        )
                    entity_id_cache[norm] = eid
                    return eid

                ecur = self.conn.execute(
                    """
                    INSERT INTO entities(name, normalized_name, entity_type, description)
                    VALUES (?, ?, ?, ?)
                    """,
                    (ent.name, norm, ent.entity_type, ent.description),
                )
                eid = int(ecur.lastrowid)
                self.conn.execute(
                    "INSERT INTO fts_entities(rowid, name, normalized_name, description) VALUES (?, ?, ?, ?)",
                    (eid, ent.name, norm, ent.description),
                )
                vec = entity_embeddings.get(norm)
                if vec is not None:
                    self.conn.execute(
                        "INSERT INTO vec_entities(rowid, embedding) VALUES (?, ?)",
                        (eid, serialize_f32(vec)),
                    )
                entity_id_cache[norm] = eid
                return eid

            for idx, chunk in enumerate(chunks):
                pos = chunk.position
                ccur = self.conn.execute(
                    """
                    INSERT INTO chunks(
                        doc_id, chunk_index, content, section_title, page_or_sheet,
                        start_line, end_line, char_start, char_end, position_label
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        doc_id,
                        chunk.chunk_index,
                        chunk.content,
                        pos.section_title,
                        pos.page_or_sheet,
                        pos.start_line,
                        pos.end_line,
                        pos.char_start,
                        pos.char_end,
                        pos.label,
                    ),
                )
                chunk_id = int(ccur.lastrowid)

                # Vector index (sqlite-vec)
                self.conn.execute(
                    "INSERT INTO vec_chunks(rowid, embedding) VALUES (?, ?)",
                    (chunk_id, serialize_f32(chunk_embeddings[idx])),
                )
                # Lexical index (FTS5)
                self.conn.execute(
                    """
                    INSERT INTO fts_chunks(rowid, content, section_title, file_name, position_label)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (chunk_id, chunk.content, pos.section_title, file_name, pos.label),
                )

                # KG Entities & Chunk-Entity links
                ents = chunk_entities[idx] if idx < len(chunk_entities) else []
                for ent in ents:
                    eid = _ensure_entity(ent)
                    self.conn.execute(
                        "INSERT OR IGNORE INTO chunk_entities(chunk_id, entity_id) VALUES (?, ?)",
                        (chunk_id, eid),
                    )

                # KG Relations
                rels = chunk_relations[idx] if idx < len(chunk_relations) else []
                for rel in rels:
                    src_norm = " ".join(rel.source.strip().lower().split())
                    tgt_norm = " ".join(rel.target.strip().lower().split())
                    src_id = entity_id_cache.get(src_norm)
                    tgt_id = entity_id_cache.get(tgt_norm)
                    if src_id is None:
                        src_id = _ensure_entity(EntityItem(name=rel.source))
                    if tgt_id is None:
                        tgt_id = _ensure_entity(EntityItem(name=rel.target))
                    if src_id != tgt_id:
                        self.conn.execute(
                            """
                            INSERT INTO relations(
                                source_entity_id, target_entity_id, relation_type,
                                description, weight, doc_id, chunk_id
                            )
                            VALUES (?, ?, ?, ?, ?, ?, ?)
                            """,
                            (src_id, tgt_id, rel.relation_type, rel.description, rel.weight, doc_id, chunk_id),
                        )

        return doc_id

    def get_document_chunks(self, doc_id: int) -> list[dict[str, Any]]:
        """Return all stored chunks for a document ordered by `chunk_index`."""
        rows = self.conn.execute(
            """
            SELECT c.id AS chunk_id, c.doc_id, c.chunk_index, c.content,
                   c.section_title, c.page_or_sheet, c.start_line, c.end_line,
                   c.char_start, c.char_end, c.position_label,
                   d.file_path, d.file_name
            FROM chunks c
            JOIN documents d ON d.id = c.doc_id
            WHERE c.doc_id = ?
            ORDER BY c.chunk_index
            """,
            (doc_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_existing_entity_norms(self, norms: list[str]) -> set[str]:
        """Return normalized entity names that already exist and have vectors in `vec_entities`."""
        if not norms:
            return set()
        existing: set[str] = set()
        # Query in safe SQLite parameter batches
        for start in range(0, len(norms), 400):
            batch = norms[start : start + 400]
            placeholders = ",".join("?" for _ in batch)
            rows = self.conn.execute(
                f"""
                SELECT e.normalized_name
                FROM entities e
                JOIN vec_entities ve ON ve.rowid = e.id
                WHERE e.normalized_name IN ({placeholders})
                """,
                batch,
            ).fetchall()
            for r in rows:
                existing.add(str(r["normalized_name"]))
        return existing

    def get_relation_type_counts(self) -> dict[str, int]:
        """Return `{relation_type: count}` across the Knowledge Graph."""
        rows = self.conn.execute(
            "SELECT relation_type, COUNT(*) AS cnt FROM relations GROUP BY relation_type ORDER BY cnt DESC"
        ).fetchall()
        return {str(r["relation_type"]): int(r["cnt"]) for r in rows}

    def replace_document_kg(
        self,
        *,
        doc_id: int,
        chunk_entities: dict[int, list[EntityItem]],
        chunk_relations: dict[int, list[RelationItem]],
        entity_embeddings: dict[str, list[float]],
    ) -> tuple[int, int]:
        """Atomically replace only the KG subgraph (entities/links/relations) for `doc_id`.

        Leaves `documents`, `chunks`, `vec_chunks`, and `fts_chunks` untouched, then prunes
        orphaned entities that are no longer referenced anywhere in the database.
        """
        with self.conn:
            # Remove old KG links & relations belonging to this document
            self.conn.execute(
                """
                DELETE FROM chunk_entities
                WHERE chunk_id IN (SELECT id FROM chunks WHERE doc_id = ?)
                """,
                (doc_id,),
            )
            self.conn.execute("DELETE FROM relations WHERE doc_id = ?", (doc_id,))

            entity_id_cache: dict[str, int] = {}

            def _ensure_entity(ent: EntityItem) -> int:
                norm = ent.normalized_name
                if norm in entity_id_cache:
                    return entity_id_cache[norm]

                row = self.conn.execute(
                    "SELECT id, name, entity_type, description FROM entities WHERE normalized_name = ?",
                    (norm,),
                ).fetchone()
                if row is not None:
                    eid = int(row["id"])
                    new_type = str(row["entity_type"])
                    new_desc = str(row["description"])
                    updated = False
                    if ent.entity_type and ent.entity_type != "CONCEPT" and new_type in ("CONCEPT", "SECTION", ""):
                        new_type = ent.entity_type
                        updated = True
                    if ent.description and not new_desc:
                        new_desc = ent.description
                        updated = True
                    if updated:
                        self.conn.execute(
                            "UPDATE entities SET entity_type = ?, description = ? WHERE id = ?",
                            (new_type, new_desc, eid),
                        )
                        self.conn.execute("DELETE FROM fts_entities WHERE rowid = ?", (eid,))
                        self.conn.execute(
                            "INSERT INTO fts_entities(rowid, name, normalized_name, description) VALUES (?, ?, ?, ?)",
                            (eid, str(row["name"]), norm, new_desc),
                        )
                    vec = entity_embeddings.get(norm)
                    if vec is not None:
                        has_vec = self.conn.execute(
                            "SELECT 1 FROM vec_entities WHERE rowid = ?", (eid,)
                        ).fetchone()
                        if has_vec is None:
                            self.conn.execute(
                                "INSERT INTO vec_entities(rowid, embedding) VALUES (?, ?)",
                                (eid, serialize_f32(vec)),
                            )
                    entity_id_cache[norm] = eid
                    return eid

                ecur = self.conn.execute(
                    """
                    INSERT INTO entities(name, normalized_name, entity_type, description)
                    VALUES (?, ?, ?, ?)
                    """,
                    (ent.name, norm, ent.entity_type, ent.description),
                )
                eid = int(ecur.lastrowid)
                self.conn.execute(
                    "INSERT INTO fts_entities(rowid, name, normalized_name, description) VALUES (?, ?, ?, ?)",
                    (eid, ent.name, norm, ent.description),
                )
                vec = entity_embeddings.get(norm)
                if vec is not None:
                    self.conn.execute(
                        "INSERT INTO vec_entities(rowid, embedding) VALUES (?, ?)",
                        (eid, serialize_f32(vec)),
                    )
                entity_id_cache[norm] = eid
                return eid

            linked_ents: set[int] = set()
            written_rels = 0
            all_chunk_ids = sorted(set(chunk_entities.keys()) | set(chunk_relations.keys()))
            for chunk_id in all_chunk_ids:
                for ent in chunk_entities.get(chunk_id, []):
                    eid = _ensure_entity(ent)
                    linked_ents.add(eid)
                    self.conn.execute(
                        "INSERT OR IGNORE INTO chunk_entities(chunk_id, entity_id) VALUES (?, ?)",
                        (chunk_id, eid),
                    )
                for rel in chunk_relations.get(chunk_id, []):
                    src_norm = " ".join(rel.source.strip().lower().split())
                    tgt_norm = " ".join(rel.target.strip().lower().split())
                    if not src_norm or not tgt_norm or src_norm == tgt_norm:
                        continue
                    src_id = entity_id_cache.get(src_norm)
                    tgt_id = entity_id_cache.get(tgt_norm)
                    if src_id is None:
                        src_id = _ensure_entity(EntityItem(name=rel.source))
                    if tgt_id is None:
                        tgt_id = _ensure_entity(EntityItem(name=rel.target))
                    if src_id != tgt_id:
                        linked_ents.add(src_id)
                        linked_ents.add(tgt_id)
                        self.conn.execute(
                            "INSERT OR IGNORE INTO chunk_entities(chunk_id, entity_id) VALUES (?, ?)",
                            (chunk_id, src_id),
                        )
                        self.conn.execute(
                            "INSERT OR IGNORE INTO chunk_entities(chunk_id, entity_id) VALUES (?, ?)",
                            (chunk_id, tgt_id),
                        )
                        self.conn.execute(
                            """
                            INSERT INTO relations(
                                source_entity_id, target_entity_id, relation_type,
                                description, weight, doc_id, chunk_id
                            )
                            VALUES (?, ?, ?, ?, ?, ?, ?)
                            """,
                            (src_id, tgt_id, rel.relation_type, rel.description, rel.weight, doc_id, chunk_id),
                        )
                        written_rels += 1

            self._prune_orphan_entities_in_tx()
        return (len(linked_ents), written_rels)

    def search_vector_chunks(self, query_vec: list[float], top_k: int = 20) -> list[tuple[int, float]]:
        """KNN search over `vec_chunks` using sqlite-vec."""
        rows = self.conn.execute(
            """
            SELECT rowid, distance
            FROM vec_chunks
            WHERE embedding MATCH ? AND k = ?
            ORDER BY distance
            """,
            (serialize_f32(query_vec), top_k),
        ).fetchall()
        return [(int(r["rowid"]), float(r["distance"])) for r in rows]

    def search_vector_entities(self, query_vec: list[float], top_k: int = 10) -> list[tuple[int, float]]:
        """KNN search over `vec_entities` using sqlite-vec."""
        rows = self.conn.execute(
            """
            SELECT rowid, distance
            FROM vec_entities
            WHERE embedding MATCH ? AND k = ?
            ORDER BY distance
            """,
            (serialize_f32(query_vec), top_k),
        ).fetchall()
        return [(int(r["rowid"]), float(r["distance"])) for r in rows]

    def search_entities_by_text(self, query_text: str, limit: int = 10) -> list[int]:
        """Find entities matching query text using the `fts_entities` FTS5 index."""
        fts_q = _safe_fts_query(query_text)
        if not fts_q:
            return []
        tokens = [t.lower() for t in _FTS_TOKEN_RE.findall(query_text) if len(t) >= 2]
        token_set = set(tokens)
        q_low = query_text.lower()

        cand_limit = max(limit * 6, 48)
        rows = self.conn.execute(
            """
            SELECT rowid AS id, normalized_name, bm25(fts_entities) AS score
            FROM fts_entities
            WHERE fts_entities MATCH ?
            ORDER BY score
            LIMIT ?
            """,
            (fts_q, cand_limit),
        ).fetchall()

        if not rows:
            return []

        # Prioritize longer, exact boundary-aware entity matches in the query, then fill with BM25 matches
        exact_candidates: list[tuple[int, int]] = []
        bm25_fallback: list[int] = []
        for r in rows:
            eid = int(r["id"])
            ename = str(r["normalized_name"])
            is_exact = False
            if len(ename) >= 2:
                if ename in token_set:
                    is_exact = True
                elif (len(ename) >= 3 or not ename.isascii()) and ename in q_low:
                    left = r"(?<![A-Za-z0-9_])" if _ASCII_WORD_CHAR_RE.match(ename[0]) else ""
                    right = r"(?![A-Za-z0-9_])" if _ASCII_WORD_CHAR_RE.match(ename[-1]) else ""
                    if (not left and not right) or re.search(f"{left}{re.escape(ename)}{right}", q_low):
                        is_exact = True
            if is_exact:
                exact_candidates.append((len(ename), eid))
            else:
                bm25_fallback.append(eid)

        exact_candidates.sort(key=lambda item: item[0], reverse=True)
        matched: list[int] = []
        seen: set[int] = set()
        for _elen, eid in exact_candidates:
            if eid not in seen:
                seen.add(eid)
                matched.append(eid)
                if len(matched) >= limit:
                    return matched
        for eid in bm25_fallback:
            if eid not in seen:
                seen.add(eid)
                matched.append(eid)
                if len(matched) >= limit:
                    return matched
        return matched

    def search_fts_chunks(self, query_text: str, top_k: int = 20) -> list[tuple[int, float]]:
        """BM25 lexical search over SQLite FTS5."""
        fts_q = _safe_fts_query(query_text)
        if not fts_q:
            return []
        rows = self.conn.execute(
            """
            SELECT rowid, bm25(fts_chunks) AS score
            FROM fts_chunks
            WHERE fts_chunks MATCH ?
            ORDER BY score
            LIMIT ?
            """,
            (fts_q, top_k),
        ).fetchall()
        return [(int(r["rowid"]), float(r["score"])) for r in rows]

    def _get_entity_chunk_dfs(self, entity_ids: list[int]) -> dict[int, int]:
        """Return chunk document frequency (`df`) for each entity ID."""
        if not entity_ids:
            return {}
        placeholders = ",".join("?" for _ in entity_ids)
        rows = self.conn.execute(
            f"""
            SELECT entity_id, COUNT(*) AS df
            FROM chunk_entities
            WHERE entity_id IN ({placeholders})
            GROUP BY entity_id
            """,
            entity_ids,
        ).fetchall()
        return {int(r["entity_id"]): int(r["df"]) for r in rows}

    def expand_graph(
        self,
        seed_entity_ids: list[int],
        hops: int = 1,
        max_triples: int = 25,
        *,
        seed_weights: dict[int, float] | None = None,
        max_hub_ratio: float = 0.05,
        max_hub_chunks: int = 150,
    ) -> dict[str, Any]:
        """Traverse Knowledge Graph with IDF damping, hub capping, and degree-normalized propagation.

        Suppresses mega-hub entities (e.g., `Page 1`, generic terms appearing across a large share
        of chunks) from blowing up 1-hop fan-out, and weights chunk scores by entity specificity
        (`idf(e) / sqrt(df(e))`) combined with propagated seed mass.
        """
        if not seed_entity_ids:
            return {"entities": [], "triples": [], "chunk_scores": {}, "chunk_entity_names": {}}

        unique_seeds: list[int] = []
        seen_seed_set: set[int] = set()
        for eid in seed_entity_ids:
            if eid not in seen_seed_set:
                seen_seed_set.add(eid)
                unique_seeds.append(eid)

        total_chunks_row = self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()
        total_chunks = max(1, int(total_chunks_row[0]) if total_chunks_row else 1)

        # Apply hard hub cutoff only on non-trivial corpora; tiny DBs still get smooth IDF damping
        hub_cap: int | None = None
        if total_chunks >= 40 and max_hub_ratio > 0:
            hub_cap = max(25, min(max_hub_chunks, int(total_chunks * max_hub_ratio)))

        entity_dfs: dict[int, int] = self._get_entity_chunk_dfs(unique_seeds)

        def _idf(df: int) -> float:
            return math.log1p((total_chunks + 1.0) / (max(1, df) + 1.0))

        def _is_hub(eid: int) -> bool:
            return hub_cap is not None and entity_dfs.get(eid, 1) > hub_cap

        # Initialize seed mass (damping mega-hub seeds)
        entity_mass: dict[int, float] = {}
        for eid in unique_seeds:
            base_w = float(seed_weights.get(eid, 1.0)) if seed_weights else 1.0
            base_w = max(0.05, base_w)
            if _is_hub(eid):
                base_w *= 0.15
            entity_mass[eid] = base_w

        # Start traversal from non-hub seeds (fallback to lowest-df seeds if all seeds are hubs)
        non_hub_seeds = [eid for eid in unique_seeds if not _is_hub(eid)]
        if non_hub_seeds:
            frontier = set(non_hub_seeds)
        else:
            lowest_df_seeds = sorted(unique_seeds, key=lambda eid: entity_dfs.get(eid, 1))[:2]
            frontier = set(lowest_df_seeds)

        visited: set[int] = set(unique_seeds)
        triples: list[dict[str, Any]] = []
        triple_scores: list[float] = []
        seen_rel_ids: set[int] = set()
        seen_triple_keys: set[tuple[int, str, int]] = set()

        for hop in range(max(1, hops)):
            if not frontier or len(triples) >= max_triples:
                break
            placeholders = ",".join("?" for _ in frontier)
            params = list(frontier) + list(frontier)
            fetch_limit = max(max_triples * 6, 80)
            rows = self.conn.execute(
                f"""
                SELECT r.id, r.relation_type, r.description, r.weight, r.chunk_id,
                       es.id AS src_id, es.name AS src_name, es.entity_type AS src_type,
                       et.id AS tgt_id, et.name AS tgt_name, et.entity_type AS tgt_type
                FROM relations r
                JOIN entities es ON es.id = r.source_entity_id
                JOIN entities et ON et.id = r.target_entity_id
                WHERE r.source_entity_id IN ({placeholders})
                   OR r.target_entity_id IN ({placeholders})
                ORDER BY r.weight DESC
                LIMIT ?
                """,
                params + [fetch_limit],
            ).fetchall()

            if not rows:
                break

            # Fetch chunk frequencies for any newly encountered endpoint entities
            unknown_eids = [
                nid
                for r in rows
                for nid in (int(r["src_id"]), int(r["tgt_id"]))
                if nid not in entity_dfs
            ]
            if unknown_eids:
                entity_dfs.update(self._get_entity_chunk_dfs(list(set(unknown_eids))))

            # Compute per-frontier out-degree in this candidate pool for PPR-style normalization
            frontier_deg: dict[int, int] = {}
            scored_candidates: list[tuple[float, int, int, Any]] = []
            for r in rows:
                rid = int(r["id"])
                if rid in seen_rel_ids:
                    continue
                src_id = int(r["src_id"])
                tgt_id = int(r["tgt_id"])
                if src_id in frontier and tgt_id in frontier:
                    u, v = (src_id, tgt_id) if entity_mass.get(src_id, 0.0) >= entity_mass.get(tgt_id, 0.0) else (tgt_id, src_id)
                elif src_id in frontier:
                    u, v = src_id, tgt_id
                else:
                    u, v = tgt_id, src_id

                # Never traverse *into* a mega-hub neighbor unless it was already an explicit seed
                if _is_hub(v) and v not in seen_seed_set:
                    continue

                frontier_deg[u] = frontier_deg.get(u, 0) + 1
                df_v = max(1, entity_dfs.get(v, 1))
                w = max(0.1, float(r["weight"]))
                edge_score = w * entity_mass.get(u, 0.25) * (_idf(df_v) / math.sqrt(df_v))
                scored_candidates.append((edge_score, u, v, r))

            scored_candidates.sort(key=lambda item: item[0], reverse=True)
            next_frontier: set[int] = set()
            hop_decay = 0.45 / (hop + 1)

            for edge_score, u, v, r in scored_candidates:
                if len(triples) >= max_triples:
                    break
                rid = int(r["id"])
                if rid in seen_rel_ids:
                    continue
                seen_rel_ids.add(rid)
                tkey = (int(r["src_id"]), str(r["relation_type"]), int(r["tgt_id"]))
                if tkey not in seen_triple_keys:
                    seen_triple_keys.add(tkey)
                    triples.append(
                        {
                            "source": str(r["src_name"]),
                            "source_type": str(r["src_type"]),
                            "relation": str(r["relation_type"]),
                            "target": str(r["tgt_name"]),
                            "target_type": str(r["tgt_type"]),
                            "description": str(r["description"]),
                            "chunk_id": int(r["chunk_id"]),
                        }
                    )
                    triple_scores.append(edge_score)

                out_deg = max(1, frontier_deg.get(u, 1))
                w = min(1.5, max(0.1, float(r["weight"])))
                propagated = hop_decay * entity_mass.get(u, 0.25) * w / math.sqrt(out_deg)
                if v not in seen_seed_set:
                    entity_mass[v] = min(1.2, entity_mass.get(v, 0.0) + propagated)
                if v not in visited:
                    visited.add(v)
                    if not _is_hub(v):
                        next_frontier.add(v)

            frontier = next_frontier

        # Score chunks linked to non-hub visited entities using IDF / sqrt(df) weighting
        score_eids = [eid for eid in visited if not _is_hub(eid)]
        if not score_eids:
            score_eids = sorted(unique_seeds, key=lambda eid: entity_dfs.get(eid, 1))[:3]

        chunk_scores: dict[int, float] = {}
        chunk_entity_names: dict[int, list[str]] = {}
        if score_eids:
            score_placeholders = ",".join("?" for _ in score_eids)
            ce_rows = self.conn.execute(
                f"""
                SELECT ce.chunk_id, e.id AS entity_id, e.name AS entity_name
                FROM chunk_entities ce
                JOIN entities e ON e.id = ce.entity_id
                WHERE ce.entity_id IN ({score_placeholders})
                """,
                score_eids,
            ).fetchall()

            for r in ce_rows:
                cid = int(r["chunk_id"])
                eid = int(r["entity_id"])
                ename = str(r["entity_name"])
                df = max(1, entity_dfs.get(eid, 1))
                mass = entity_mass.get(eid, 0.25)
                boost = mass * (_idf(df) / math.sqrt(df))
                chunk_scores[cid] = chunk_scores.get(cid, 0.0) + boost
                names = chunk_entity_names.setdefault(cid, [])
                if ename not in names:
                    names.append(ename)

        # Boost chunks directly carrying high-scoring matched relations
        for tr, esc in zip(triples, triple_scores):
            cid = int(tr["chunk_id"])
            chunk_scores[cid] = chunk_scores.get(cid, 0.0) + min(2.0, 0.45 * esc)

        all_eids = list(visited)
        all_placeholders = ",".join("?" for _ in all_eids)
        ent_rows = self.conn.execute(
            f"SELECT id, name, entity_type, description FROM entities WHERE id IN ({all_placeholders})",
            all_eids,
        ).fetchall()

        return {
            "entities": [dict(r) for r in ent_rows],
            "triples": triples[:max_triples],
            "chunk_scores": chunk_scores,
            "chunk_entity_names": chunk_entity_names,
        }

    def get_chunk_entities(self, chunk_ids: list[int], limit: int = 10) -> list[int]:
        """Return most-specific (lowest document-frequency) entity IDs linked to `chunk_ids`."""
        if not chunk_ids:
            return []
        placeholders = ",".join("?" for _ in chunk_ids)
        rows = self.conn.execute(
            f"""
            SELECT ce.entity_id,
                   COUNT(DISTINCT ce.chunk_id) AS hit_cnt,
                   (SELECT COUNT(*) FROM chunk_entities ce2 WHERE ce2.entity_id = ce.entity_id) AS df
            FROM chunk_entities ce
            WHERE ce.chunk_id IN ({placeholders})
            GROUP BY ce.entity_id
            ORDER BY hit_cnt DESC, df ASC
            LIMIT ?
            """,
            chunk_ids + [limit],
        ).fetchall()
        return [int(r["entity_id"]) for r in rows]

    def get_chunks_by_ids(self, chunk_ids: list[int]) -> dict[int, dict[str, Any]]:
        if not chunk_ids:
            return {}
        placeholders = ",".join("?" for _ in chunk_ids)
        rows = self.conn.execute(
            f"""
            SELECT c.id AS chunk_id, c.doc_id, c.chunk_index, c.content,
                   c.section_title, c.page_or_sheet, c.start_line, c.end_line,
                   c.char_start, c.char_end, c.position_label,
                   d.file_path, d.file_name, d.temp_md_path
            FROM chunks c
            JOIN documents d ON d.id = c.doc_id
            WHERE c.id IN ({placeholders})
            """,
            chunk_ids,
        ).fetchall()
        return {int(r["chunk_id"]): dict(r) for r in rows}

    def get_chunk_with_neighbors(self, chunk_id: int, window: int = 0) -> dict[str, Any] | None:
        """Fetch a chunk and optional adjacent neighbor chunks (without duplicating the base chunk)."""
        base = self.get_chunks_by_ids([chunk_id]).get(chunk_id)
        if base is None:
            return None
        out: dict[str, Any] = {
            "chunk_id": base["chunk_id"],
            "file_path": base["file_path"],
            "position": base["position_label"],
            "content": base["content"],
        }
        if window <= 0:
            return out
        rows = self.conn.execute(
            """
            SELECT id AS chunk_id, chunk_index, content, position_label
            FROM chunks
            WHERE doc_id = ? AND chunk_index BETWEEN ? AND ? AND id != ?
            ORDER BY chunk_index
            """,
            (base["doc_id"], base["chunk_index"] - window, base["chunk_index"] + window, chunk_id),
        ).fetchall()
        if rows:
            out["neighbor_chunks"] = [
                {
                    "chunk_id": r["chunk_id"],
                    "position": r["position_label"],
                    "content": r["content"],
                }
                for r in rows
            ]
        return out
