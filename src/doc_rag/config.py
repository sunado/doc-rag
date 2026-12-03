"""Configuration management for doc-rag (TOML + environment variables)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - Python 3.10 fallback
    import tomli as tomllib


def get_project_root() -> Path:
    """Return the doc_rag source repository root (directory containing `pyproject.toml` / `models/`)."""
    here = Path(__file__).resolve()
    for parent in (here.parents[2], here.parents[1], here.parent):
        if (parent / "pyproject.toml").exists() or (parent / "models").exists() or (parent / "doc_rag.toml").exists():
            return parent
    return here.parent


def resolve_project_path(raw_path: str | Path) -> Path:
    """Resolve a path: keep absolute/`~` paths as-is, anchor relative paths to `get_project_root()`."""
    p = Path(raw_path).expanduser()
    if p.is_absolute():
        return p.resolve()
    return (get_project_root() / p).resolve()


class PathsConfig(BaseModel):
    temp_dir: Path = Field(default=Path(".temp"))
    data_dir: Path = Field(default=Path(".data"))
    db_path: Path = Field(default=Path(".data/knowledge_graph.db"))
    hash_file: Path = Field(default=Path(".data/hashes.json"))


class LLMConfig(BaseModel):
    backend: Literal["llama-server", "llama-cpp-python"] = "llama-server"
    base_url: str = "http://127.0.0.1:9992/v1"
    api_key: str = "not-needed"
    model: str = "LFM2.5-1.2B-Instruct-Q4_K_M"
    model_path: str = "models/LFM2.5-1.2B-Instruct-Q4_K_M.gguf"
    device: Literal["cpu", "cuda"] = "cpu"
    n_gpu_layers: int = 0
    context_size: int = 8192
    # 0 = auto (4 slots on cuda for continuous batching, 1 on cpu)
    parallel_slots: int = 0
    flash_attn: Literal["on", "off", "auto"] = "on"
    # KV cache quantization types (empty = auto: q8_0 on GPU/cuda, q4_0 on cpu)
    cache_type_k: str = ""
    cache_type_v: str = ""
    temperature: float = 0.2
    # MiniCPM5 recommends min_p=0.0 on llama.cpp to avoid repetition loops
    min_p: float = 0.0
    # Disable thinking/reasoning mode by default (prevents token budget exhaustion on MiniCPM5)
    enable_thinking: bool = False
    max_tokens: int = 2048
    timeout_seconds: float = 120.0
    auto_start_server: bool = False
    llama_server_bin: str = "llama-server"

    def effective_gpu_layers(self) -> int:
        if self.device == "cuda":
            return self.n_gpu_layers if self.n_gpu_layers != 0 else 99
        return 0

    def effective_parallel_slots(self) -> int:
        if self.parallel_slots > 0:
            return self.parallel_slots
        return 4 if self.device == "cuda" else 1

    def effective_cache_type_k(self) -> str:
        if self.cache_type_k.strip():
            return self.cache_type_k.strip()
        return "q8_0"

    def effective_cache_type_v(self) -> str:
        if self.cache_type_v.strip():
            return self.cache_type_v.strip()
        return "q8_0"


class EmbeddingConfig(BaseModel):
    provider: Literal["fastembed", "llama-server", "sentence-transformers", "hash"] = "sentence-transformers"
    base_url: str = "http://127.0.0.1:9993/v1"
    api_key: str = "not-needed"
    model: str = "harrier-oss-v1-270m"
    fastembed_model: str = "nomic-ai/nomic-embed-text-v1.5-Q"
    sentence_transformers_model: str = "microsoft/harrier-oss-v1-270m"
    # PyTorch dtype for local sentence-transformers ("float32" avoids slow CPU bfloat16 emulation)
    dtype: Literal["float32", "float16", "bfloat16", "auto"] = "float32"
    cache_dir: str = "models/embeddings"
    dimension: int = 640
    fallback_to_fastembed: bool = True
    fallback_to_hash: bool = True


class OCRConfig(BaseModel):
    enabled: bool = True
    engine: Literal["rapidocr", "paddleocr", "auto"] = "rapidocr"
    # RapidOCR PP-OCRv6 model tier: "medium" (default, higher accuracy & fewer retries), "small", or "tiny"
    rapidocr_model: Literal["tiny", "small", "medium"] = "medium"
    # RapidOCR CPU runtime backend: "auto" uses OpenVINO if installed (faster on Intel Xeon), else ONNX Runtime
    rapidocr_backend: Literal["auto", "onnxruntime", "openvino"] = "auto"
    device: Literal["cpu", "cuda"] = "cpu"
    # "auto" uses RapidOCR multilingual PP-OCRv6 (auto-detects mixed EN + JA + ZH + 100+ langs)
    lang: str = "auto"
    # Disable 180-deg angle classifier on first pass (zero loss on upright docs; enabled automatically on retry)
    use_angle_cls: bool = False
    # Parallel OCR worker count on CPU (0 = auto based on CPU cores, 1 = sequential)
    workers: int = 0
    # ONNX/OpenVINO intra-op threads per worker (0 = auto-balanced to avoid vCPU contention)
    intra_op_threads: int = 0
    use_structure_v3: bool = True
    # Disabled by default: direct RapidOCR + Markdown table layout is faster and avoids 1.2B LLM table truncation
    use_llm_tool_calling: bool = False
    auto_fallback_unparsed: bool = True
    # Quality assessment & automatic retry with stronger OCR model / preprocessing when output looks bad
    enable_quality_retry: bool = True
    min_confidence: float = 0.78
    retry_engine: Literal["rapidocr_server", "paddleocr", "auto", "none"] = "rapidocr_server"
    # Optional stronger LLM model/endpoint for retrying OCR Markdown cleanup if primary LLM truncates/corrupts output
    retry_llm_model: str = ""
    retry_llm_base_url: str = ""


class ConverterConfig(BaseModel):
    backend: Literal["builtin", "markitdown"] = "builtin"
    extensions: list[str] = Field(
        default_factory=lambda: [".doc", ".docx", ".pdf", ".xlsx", ".xls", ".ppt", ".pptx", ".txt", ".md"]
    )
    render_scanned_pdf_pages: bool = True
    extract_pdf_embedded_images: bool = False
    pdf_render_dpi: int = 200
    scanned_page_min_chars: int = 40


class IndexingConfig(BaseModel):
    chunk_size: int = 1500
    chunk_overlap: int = 200
    extract_kg_with_llm: bool = False
    max_entities_per_chunk: int = 12
    # Batch adjacent chunks into one KG LLM call (keeps retrieval chunks small for exact citations)
    kg_batch_chars: int = 3200
    kg_batch_max_chunks: int = 4
    # Compact JSON output schema & llama-server response_format enforcement
    kg_compact_schema: bool = True
    kg_use_json_schema: bool = True
    kg_max_tokens: int = 384
    # Smart hybrid routing (heuristic for very short/table chunks) + content-hash deduplication cache
    kg_smart_routing: bool = True
    kg_min_chunk_chars: int = 140
    kg_skip_tables: bool = True
    kg_cache_enabled: bool = True
    # Parallel KG LLM workers (0 = auto: 4 on cuda llama-server, 1 on cpu / llama-cpp-python)
    kg_concurrency: int = 0
    # Heuristic KG language configs: ["auto"] auto-detects (e.g. en + ja), or pin ["en"], ["en", "ja"], etc.
    kg_languages: list[str] = Field(default_factory=lambda: ["auto"])
    # Optional custom directory of `<lang>.toml` files to override or extend built-in language rules
    kg_language_rules_dir: str = ""

    def effective_kg_concurrency(self, llm_config: LLMConfig) -> int:
        if llm_config.backend != "llama-server":
            return 1
        if self.kg_concurrency > 0:
            return self.kg_concurrency
        return 4 if llm_config.device == "cuda" else 1


class LinkingConfig(BaseModel):
    """Stage-2 Knowledge Graph entity & relation linking (`doc-rag link`)."""

    backend: Literal["gliner2", "llm", "heuristic"] = "gliner2"
    model: str = "fastino/gliner2.5-multi-v1"
    device: Literal["auto", "cpu", "cuda"] = "auto"
    threshold: float = 0.45
    relation_threshold: float = 0.62
    endpoint_min_confidence: float = 0.45
    batch_size: int = 8
    max_entities_per_chunk: int = 12
    max_relations_per_chunk: int = 12
    # Merge high-precision deterministic abbreviation pairs (`Full (ABBR)`) with GLiNER2 output
    keep_abbreviation_relations: bool = True
    # Suppress GLiNER2 relation extraction on dense Markdown table windows (keeps entities, avoids column hallucinations)
    skip_table_relations: bool = True
    # GLiNER2 entity label -> doc-rag KG entity_type
    entity_label_map: dict[str, str] = Field(
        default_factory=lambda: {
            "organization": "ORG",
            "person": "PERSON",
            "product": "PRODUCT",
            "technology": "TECH",
            "location": "LOCATION",
            "metric": "METRIC",
            "concept": "CONCEPT",
        }
    )
    # Concise semantic relation predicates for GLiNER2 relation extraction
    relation_labels: list[str] = Field(
        default_factory=lambda: [
            "founder_of",
            "created_by",
            "published_by",
            "uses",
            "part_of",
            "located_in",
            "manages",
            "measures",
            "applies_to",
        ]
    )


class SearchConfig(BaseModel):
    top_k: int = 8
    vector_weight: float = 0.67
    fts_weight: float = 0.33
    graph_weight: float = 0.0
    # Auto-enable KG traversal only when the target DB has been linked via `doc-rag link`
    auto_enable_linked_graph: bool = True
    linked_graph_weight: float = 0.15
    graph_hops: int = 1
    rrf_k: int = 60
    max_context_chars: int = 10000
    # Compact / MCP snippet budgets: adaptive rank-weighted 1-shot budget so top hits stay complete
    snippet_chars: int = 380
    top_snippet_chars: int = 1150
    compact_max_total_chars: int = 2600
    citation_preview_chars: int = 160


class MCPConfig(BaseModel):
    transport: Literal["stdio", "streamable-http", "sse"] = "stdio"
    host: str = "127.0.0.1"
    port: int = 8765
    # Token-lean tool results by default: minified JSON text (no duplicated structuredContent),
    # deduplicated `files` maps, short positions, and no hashes/temp paths. Tools accept
    # `compact=False` per call for the verbose payload.
    compact: bool = True


class ViewerConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 9749
    open_browser: bool = True


def _resolve_target_scope(target_path: Path) -> str:
    """Return a filesystem-safe subfolder name matching the target folder (or file stem)."""
    if target_path.is_file() or (not target_path.exists() and target_path.suffix):
        raw = target_path.stem or target_path.name
    else:
        raw = target_path.name
    cleaned = "".join(ch if (ch.isalnum() or ch in ("-", "_", ".")) else "_" for ch in raw.strip())
    cleaned = cleaned.strip("._")
    return cleaned or "root"


class AppConfig(BaseModel):
    paths: PathsConfig = Field(default_factory=PathsConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    ocr: OCRConfig = Field(default_factory=OCRConfig)
    converter: ConverterConfig = Field(default_factory=ConverterConfig)
    indexing: IndexingConfig = Field(default_factory=IndexingConfig)
    linking: LinkingConfig = Field(default_factory=LinkingConfig)
    search: SearchConfig = Field(default_factory=SearchConfig)
    mcp: MCPConfig = Field(default_factory=MCPConfig)
    viewer: ViewerConfig = Field(default_factory=ViewerConfig)

    def resolve_paths(self, base_dir: Path | None = None) -> "AppConfig":
        root = (base_dir or Path.cwd()).resolve()
        if not self.paths.temp_dir.is_absolute():
            self.paths.temp_dir = (root / self.paths.temp_dir).resolve()
        if not self.paths.data_dir.is_absolute():
            self.paths.data_dir = (root / self.paths.data_dir).resolve()
        if not self.paths.db_path.is_absolute():
            self.paths.db_path = (root / self.paths.db_path).resolve()
        if not self.paths.hash_file.is_absolute():
            self.paths.hash_file = (root / self.paths.hash_file).resolve()

        # Lock relative model paths (e.g. `models/embeddings`, `models/*.gguf`) to the source code directory
        # so running `doc-rag` from another working directory never creates a new `./models/` folder.
        if self.llm.model_path:
            self.llm.model_path = str(resolve_project_path(self.llm.model_path))
        if self.embedding.cache_dir:
            self.embedding.cache_dir = str(resolve_project_path(self.embedding.cache_dir))
        return self

    def apply_target_sibling_layout(
        self,
        target_folder: Path,
        *,
        temp_dir_override: Path | None = None,
        data_dir_override: Path | None = None,
        db_path_override: Path | None = None,
    ) -> "AppConfig":
        """Place `.temp/<target_name>` and `.data/<target_name>` at the same level as `target_folder`.

        Scoping by target folder name avoids conflicts when multiple folders under the same
        parent directory are indexed independently (e.g. `sample/data1` and `sample/data2`).
        """
        resolved_target = target_folder.expanduser().resolve()
        sibling_root = (
            resolved_target.parent
            if resolved_target.parent != resolved_target
            else resolved_target
        )
        scope = _resolve_target_scope(resolved_target)
        self.paths.temp_dir = (
            temp_dir_override.expanduser().resolve()
            if temp_dir_override is not None
            else (sibling_root / ".temp" / scope).resolve()
        )
        self.paths.data_dir = (
            data_dir_override.expanduser().resolve()
            if data_dir_override is not None
            else (sibling_root / ".data" / scope).resolve()
        )
        self.paths.db_path = (
            db_path_override.expanduser().resolve()
            if db_path_override is not None
            else (self.paths.data_dir / "knowledge_graph.db").resolve()
        )
        self.paths.hash_file = (self.paths.data_dir / "hashes.json").resolve()
        return self


def _apply_env_overrides(data: dict[str, Any]) -> dict[str, Any]:
    """Allow lightweight environment overrides for CI, Windows, and Linux scripts."""
    mapping = {
        "DOC_RAG_TEMP_DIR": ("paths", "temp_dir"),
        "DOC_RAG_DATA_DIR": ("paths", "data_dir"),
        "DOC_RAG_DB_PATH": ("paths", "db_path"),
        "DOC_RAG_HASH_FILE": ("paths", "hash_file"),
        "DOC_RAG_LLM_BACKEND": ("llm", "backend"),
        "DOC_RAG_LLM_BASE_URL": ("llm", "base_url"),
        "DOC_RAG_LLM_MODEL": ("llm", "model"),
        "DOC_RAG_LLM_MODEL_PATH": ("llm", "model_path"),
        "DOC_RAG_LLM_ENABLE_THINKING": ("llm", "enable_thinking"),
        "DOC_RAG_DEVICE": ("llm", "device"),
        "DOC_RAG_EMBEDDING_PROVIDER": ("embedding", "provider"),
        "DOC_RAG_EMBEDDING_BASE_URL": ("embedding", "base_url"),
        "DOC_RAG_EMBEDDING_MODEL": ("embedding", "model"),
        "DOC_RAG_FASTEMBED_MODEL": ("embedding", "fastembed_model"),
        "DOC_RAG_SENTENCE_TRANSFORMERS_MODEL": ("embedding", "sentence_transformers_model"),
        "DOC_RAG_EMBEDDING_CACHE_DIR": ("embedding", "cache_dir"),
        "DOC_RAG_OCR_ENGINE": ("ocr", "engine"),
        "DOC_RAG_OCR_RAPIDOCR_MODEL": ("ocr", "rapidocr_model"),
        "DOC_RAG_OCR_DEVICE": ("ocr", "device"),
        "DOC_RAG_OCR_LANG": ("ocr", "lang"),
        "DOC_RAG_OCR_RETRY_ENGINE": ("ocr", "retry_engine"),
        "DOC_RAG_OCR_RETRY_LLM_MODEL": ("ocr", "retry_llm_model"),
        "DOC_RAG_OCR_RETRY_LLM_BASE_URL": ("ocr", "retry_llm_base_url"),
        "DOC_RAG_KG_CONCURRENCY": ("indexing", "kg_concurrency"),
        "DOC_RAG_KG_BATCH_CHARS": ("indexing", "kg_batch_chars"),
        "DOC_RAG_KG_LANGUAGE_RULES_DIR": ("indexing", "kg_language_rules_dir"),
        "DOC_RAG_LINK_BACKEND": ("linking", "backend"),
        "DOC_RAG_LINK_MODEL": ("linking", "model"),
        "DOC_RAG_LINK_DEVICE": ("linking", "device"),
        "DOC_RAG_LINK_THRESHOLD": ("linking", "threshold"),
        "DOC_RAG_LINK_BATCH_SIZE": ("linking", "batch_size"),
        "DOC_RAG_SEARCH_GRAPH_WEIGHT": ("search", "graph_weight"),
        "DOC_RAG_SEARCH_AUTO_ENABLE_LINKED_GRAPH": ("search", "auto_enable_linked_graph"),
        "DOC_RAG_SEARCH_LINKED_GRAPH_WEIGHT": ("search", "linked_graph_weight"),
        "DOC_RAG_SEARCH_SNIPPET_CHARS": ("search", "snippet_chars"),
        "DOC_RAG_SEARCH_TOP_SNIPPET_CHARS": ("search", "top_snippet_chars"),
        "DOC_RAG_SEARCH_COMPACT_MAX_TOTAL_CHARS": ("search", "compact_max_total_chars"),
        "DOC_RAG_SEARCH_CITATION_PREVIEW_CHARS": ("search", "citation_preview_chars"),
        "DOC_RAG_MCP_COMPACT": ("mcp", "compact"),
    }
    for env_key, (section, field_name) in mapping.items():
        val = os.environ.get(env_key)
        if val is not None and val != "":
            data.setdefault(section, {})[field_name] = val
    kg_langs_env = os.environ.get("DOC_RAG_KG_LANGUAGES")
    if kg_langs_env is not None and kg_langs_env.strip():
        langs = [part.strip() for part in kg_langs_env.split(",") if part.strip()]
        if langs:
            data.setdefault("indexing", {})["kg_languages"] = langs
    if "DOC_RAG_DEVICE" in os.environ and "DOC_RAG_OCR_DEVICE" not in os.environ:
        dev = os.environ["DOC_RAG_DEVICE"].strip().lower()
        if dev in ("cpu", "cuda"):
            data.setdefault("ocr", {})["device"] = dev
    return data


def load_config(config_path: Path | None = None, base_dir: Path | None = None) -> AppConfig:
    """Load config from TOML file (defaults to ./doc_rag.toml if present) + env vars."""
    data: dict[str, Any] = {}
    chosen: Path | None = None

    if config_path is not None:
        chosen = config_path.expanduser().resolve()
        if not chosen.exists():
            raise FileNotFoundError(f"Config file not found: {chosen}")
    else:
        default_candidate = (base_dir or Path.cwd()) / "doc_rag.toml"
        if default_candidate.exists():
            chosen = default_candidate
        elif base_dir is None:
            project_candidate = get_project_root() / "doc_rag.toml"
            if project_candidate.exists():
                chosen = project_candidate

    if chosen is not None:
        with chosen.open("rb") as f:
            data = tomllib.load(f)

    data = _apply_env_overrides(data)
    cfg = AppConfig.model_validate(data)
    cfg.resolve_paths(base_dir=chosen.parent if chosen else base_dir)
    return cfg
