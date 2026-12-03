"""Full indexing and SHA-256 hash-based incremental Knowledge Graph updater."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

from doc_rag.config import AppConfig
from doc_rag.converters import (
    compute_file_hash,
    convert_single_document,
    discover_documents,
    normalize_file_path,
)
from doc_rag.data_artifacts import ensure_data_dir_artifacts, write_hash_manifest
from doc_rag.kg import KnowledgeGraphExtractor, KnowledgeGraphStore, chunk_markdown_document
from doc_rag.llm import EmbeddingClient, ImageOCRAgent, LLMClient
from doc_rag.models import EntityItem, IndexSummary, RelationItem
from doc_rag.ocr import PaddleOCRService

logger = logging.getLogger(__name__)


def _is_within_folder(path_str: str, folder: Path) -> bool:
    try:
        Path(path_str).resolve().relative_to(folder.resolve())
        return True
    except ValueError:
        return False


class DocumentIndexer:
    """Orchestrates: discover -> convert to .temp md -> LLM tool-call PaddleOCR -> chunk -> KG -> sqlite-vec."""

    def __init__(
        self,
        config: AppConfig,
        store: KnowledgeGraphStore | None = None,
        llm_client: LLMClient | None = None,
        embedding_client: EmbeddingClient | None = None,
        ocr_service: PaddleOCRService | None = None,
    ) -> None:
        self.config = config
        self._owns_store = store is None
        self._owns_llm = llm_client is None
        self._owns_emb = embedding_client is None

        self.llm_client = llm_client or LLMClient(config.llm)
        self.embedding_client = embedding_client or EmbeddingClient(config.embedding)

        # If creating a brand-new DB, adopt the configured embedding model's native dimension
        if store is None and not config.paths.db_path.exists() and hasattr(self.embedding_client, "resolve_dimension"):
            config.embedding.dimension = self.embedding_client.resolve_dimension()

        self.store = store or KnowledgeGraphStore(
            db_path=config.paths.db_path,
            embedding_dim=config.embedding.dimension,
        )
        # Keep embedding dimension synced with existing DB if DB already existed
        self.config.embedding.dimension = self.store.embedding_dim

        self.ocr_service = ocr_service or PaddleOCRService(config.ocr)
        self.ocr_agent = ImageOCRAgent(
            llm_client=self.llm_client,
            ocr_service=self.ocr_service,
            ocr_config=config.ocr,
        )
        self.kg_extractor = KnowledgeGraphExtractor(
            llm_client=self.llm_client,
            config=config.indexing,
        )

    def close(self) -> None:
        if self._owns_store:
            self.store.close()
        if self._owns_llm:
            self.llm_client.close()
        if self._owns_emb:
            self.embedding_client.close()
        close_ocr = getattr(self.ocr_service, "close", None)
        if callable(close_ocr):
            close_ocr()

    def __enter__(self) -> "DocumentIndexer":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _index_single_file(
        self,
        file_path: Path,
        root_folder: Path,
        on_status: Callable[[str], None] | None = None,
    ) -> tuple[int, int, int, int, int]:
        """Convert, OCR via tool calls, chunk, extract KG, embed, and upsert one file."""
        converted = convert_single_document(
            source_path=file_path,
            config=self.config,
            root_folder=root_folder,
            ocr_agent=self.ocr_agent,
            run_ocr=self.config.ocr.enabled,
            on_status=on_status,
        )

        chunks = chunk_markdown_document(
            markdown=converted.markdown,
            source_path=converted.source_path,
            chunk_size=self.config.indexing.chunk_size,
            chunk_overlap=self.config.indexing.chunk_overlap,
        )

        if not chunks:
            # Store an empty placeholder chunk so file hash is still tracked cleanly
            chunk_embeddings: list[list[float]] = []
            chunk_entities: list[list[EntityItem]] = []
            chunk_relations: list[list[RelationItem]] = []
            entity_embeddings: dict[str, list[float]] = {}
            total_rels = 0
        else:
            chunk_texts = [c.content for c in chunks]
            chunk_embeddings = self.embedding_client.embed_texts(chunk_texts)

            concurrency = self.config.indexing.effective_kg_concurrency(self.config.llm)
            kg_results = self.kg_extractor.extract_chunks(chunks, concurrency=concurrency)
            kg_stats = self.kg_extractor.last_stats
            if on_status and self.config.indexing.extract_kg_with_llm and len(chunks) > 0:
                on_status(
                    f"  KG extracted ({len(chunks)} chunks -> "
                    f"{kg_stats.llm_calls} LLM calls, "
                    f"{kg_stats.cache_hits} cached, "
                    f"{kg_stats.heuristic_routed} heuristic-routed"
                    + (f", workers={concurrency}" if concurrency > 1 else "")
                    + ")"
                )

            chunk_entities = []
            chunk_relations = []
            unique_entities: dict[str, EntityItem] = {}
            total_rels = 0

            for kg_res in kg_results:
                chunk_entities.append(kg_res.entities)
                chunk_relations.append(kg_res.relations)
                total_rels += len(kg_res.relations)
                for ent in kg_res.entities:
                    norm = ent.normalized_name
                    if norm not in unique_entities:
                        unique_entities[norm] = ent

            # Embed unique entities for semantic KG entrypoints in sqlite-vec
            ent_keys = list(unique_entities.keys())
            ent_texts = [
                f"{unique_entities[k].name} ({unique_entities[k].entity_type}): {unique_entities[k].description}".strip(": ")
                for k in ent_keys
            ]
            ent_vecs = self.embedding_client.embed_texts(ent_texts) if ent_texts else []
            entity_embeddings = dict(zip(ent_keys, ent_vecs))

        self.store.upsert_document(
            file_path=normalize_file_path(converted.source_path),
            file_name=converted.source_path.name,
            file_ext=converted.source_path.suffix.lower(),
            file_hash=converted.file_hash,
            file_size=converted.file_size,
            mtime=converted.mtime,
            temp_md_path=str(converted.temp_md_path),
            chunks=chunks,
            chunk_embeddings=chunk_embeddings,
            chunk_entities=chunk_entities,
            chunk_relations=chunk_relations,
            entity_embeddings=entity_embeddings,
        )
        if hasattr(self.store, "set_meta"):
            provider_used = getattr(self.embedding_client, "active_provider", self.config.embedding.provider)
            model_used = getattr(self.embedding_client, "active_model", self.config.embedding.model)
            self.store.set_meta("embedding_provider", str(provider_used))
            self.store.set_meta("embedding_model", str(model_used))

        return (
            len(chunks),
            len(entity_embeddings),
            total_rels,
            converted.ocr_tool_calls_used,
            converted.ocr_fallback_used,
        )

    def _sync_data_artifacts(self, root_folder: Path) -> None:
        data_dir = self.config.paths.db_path.parent
        hash_file = self.config.paths.hash_file
        if hash_file.parent != data_dir:
            hash_file = data_dir / "hashes.json"
        self.config.paths.temp_dir.mkdir(parents=True, exist_ok=True)
        ensure_data_dir_artifacts(
            data_dir=data_dir,
            db_path=self.config.paths.db_path,
            hash_file=hash_file,
            target_folder=root_folder,
        )
        write_hash_manifest(
            hash_file=hash_file,
            documents=self.store.list_documents(),
            target_folder=root_folder,
        )

    def index_folder(
        self,
        folder: Path,
        force: bool = False,
        on_progress: Callable[[str], None] | None = None,
    ) -> IndexSummary:
        """Index all supported files in `folder` (skips unchanged unless `force=True`)."""
        root = folder.expanduser().resolve()
        self.config.paths.temp_dir.mkdir(parents=True, exist_ok=True)
        files = discover_documents(root, self.config.converter.extensions)
        existing_hashes = self.store.get_document_hashes()

        summary = IndexSummary(folder=str(root), total_discovered=len(files))

        for file_path in files:
            key = normalize_file_path(file_path)
            try:
                current_hash = compute_file_hash(file_path)
                if not force and existing_hashes.get(key) == current_hash:
                    summary.skipped += 1
                    if on_progress:
                        on_progress(f"Skipped (unchanged): {file_path.name}")
                    continue

                is_update = key in existing_hashes
                if on_progress:
                    verb = "Re-indexing" if is_update else "Indexing"
                    on_progress(f"{verb}: {file_path.name}")

                n_chunks, n_ents, n_rels, n_ocr_tc, n_ocr_fb = self._index_single_file(
                    file_path=file_path,
                    root_folder=root,
                    on_status=on_progress,
                )
                if is_update:
                    summary.updated += 1
                else:
                    summary.indexed += 1
                summary.total_chunks += n_chunks
                summary.total_entities += n_ents
                summary.total_relations += n_rels
                summary.ocr_tool_calls += n_ocr_tc
                summary.ocr_fallbacks += n_ocr_fb
            except Exception as exc:
                logger.exception("Failed indexing %s", file_path)
                summary.failed.append({"file": str(file_path), "error": str(exc)})

        self._sync_data_artifacts(root)
        return summary

    def update_folder(
        self,
        folder: Path,
        prune_deleted: bool = True,
        on_progress: Callable[[str], None] | None = None,
    ) -> IndexSummary:
        """Check file hashes to detect added, modified, and deleted files; re-index only changes."""
        root = folder.expanduser().resolve()
        files = discover_documents(root, self.config.converter.extensions)
        current_paths = {normalize_file_path(f) for f in files}
        existing_hashes = self.store.get_document_hashes()

        summary = self.index_folder(root, force=False, on_progress=on_progress)

        if prune_deleted:
            for stored_path in list(existing_hashes.keys()):
                if _is_within_folder(stored_path, root) and stored_path not in current_paths:
                    if on_progress:
                        on_progress(f"Removing deleted file from KG: {Path(stored_path).name}")
                    if self.store.delete_document_by_path(stored_path):
                        summary.deleted += 1

        self._sync_data_artifacts(root)
        return summary
