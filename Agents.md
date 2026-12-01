# Agents.md — Codebase Reference & Current Status

This document captures the architecture, module map, data flows, configuration, testing, and current repository status for **doc-rag** so agents and developers can work effectively without rescanning the entire project.

---

## 1. Project Snapshot & Current Status

- **Package**: `doc-rag` `v0.1.0` (`pyproject.toml`, Hatchling build backend, Python `>=3.10`, source root `src/doc_rag/`).
- **Entrypoints**: `doc-rag` and `doc_rag` (`doc_rag.cli:app`), plus top-level shell wrappers `./doc_rag` → `scripts/doc_rag.sh` and `doc_rag.bat` → `scripts/doc_rag.bat`.
- **Git State**: Clean working tree on `main` at commit `b9b9d0f` (`update structure`).
- **Test Status**: **36 / 36 tests passing** (`.venv/bin/pytest -q`, ~4.4s). All unit/integration tests run offline using temporary directories and mocked/local backends where appropriate.
- **Local Workspace Artifacts (gitignored)**:
  - `.venv/` — installed local virtualenv with dev + OCR deps
  - `.tools/llama.cpp/` — prebuilt `llama-server` binaries (`cuda/`, `vulkan/`, `llama-b12858/`)
  - `models/MiniCPM5-2B-Q4_K_M.gguf` — default 4-bit GGUF LLM (~1.5 GB)
  - `models/embeddings/` — cached FastEmbed ONNX model (`nomic-ai/nomic-embed-text-v1.5`)
  - `doc_rag.toml` — local runtime config (gitignored; template is `doc_rag.toml.example`)
  - `sample/` — local sample datasets (`data1/`, `data2/`) for manual testing (gitignored)

### Recent Feature Milestones (from git history)
1. `b8242a1` `init` — Core CLI, converters, sqlite-vec KG store, hybrid search, MCP server, setup/launcher scripts.
2. `eb4506f`..`b9301dc` — Setup fixes, custom OS Root CA support behind proxies, reliable binary/model download logic.
3. `acf66e8` `fix pdf parse` — Per-page PDF type classification (`text` vs `image_only` vs `empty`) so text PDFs skip unnecessary rasterization/OCR.
4. `e3f7ea0` `update engine` — Switched default OCR to **RapidOCR (ONNX Runtime)**, added `.pptx`/`.ppt` converter, added read-only `doc_rag check` estimator.
5. `8f3ae39` `add view` — Added **doc-rag Lens** (`doc_rag view`), a Starlette + Uvicorn web UI with interactive graph & file reader.
6. `1ee0a16` `optimize kg index` — Added 4 KG indexing optimizations (chunk batching, compact JSON tuple schema + `json_schema` enforcement, smart heuristic routing + SHA-256 content cache, multi-worker concurrency) and GPU KV cache / parallel slot tuning in `start_llama_server`.
7. `b9b9d0f` `update structure` — Scoped sibling `.temp/<folder>` & `.data/<folder>` layout, local **FastEmbed** default embeddings (`nomic-embed-text-v1.5-Q`, 768d) with fallback chain, OCR markdown post-processing, quality assessment & retry, and LLM OCR output validation.

---

## 2. Repository & Module Map

```text
doc_rag/
├── doc_rag / doc_rag.bat          # Top-level PATH wrappers -> scripts/doc_rag.{sh,bat}
├── pyproject.toml                 # Dependencies, optional extras, pytest config
├── doc_rag.toml.example           # Full commented config reference
├── README.md                      # User-facing summary, setup, main commands
├── Agents.md                      # This file
├── scripts/
│   ├── setup_rag.sh               # Local uv + .venv + RapidOCR/PaddleOCR + doc_rag.toml
│   ├── start_llama_server.sh      # Linux auto-downloader & launcher for llama-server (port 9992)
│   ├── start_llama_server.ps1     # Windows PowerShell auto-downloader & launcher (port 9992)
│   ├── doc_rag.sh                 # Linux CLI wrapper (activates local .venv, sets MKLDNN=0 & CA env)
│   └── doc_rag.bat                # Windows CLI wrapper
├── src/doc_rag/
│   ├── __init__.py                # Package version (__version__ = "0.1.0")
│   ├── __main__.py                # `python -m doc_rag` entrypoint
│   ├── cli.py                     # (1050L) Typer + Rich CLI (12 commands)
│   ├── config.py                  # (290L) Pydantic config models, TOML + env loader, sibling layout
│   ├── models.py                  # (179L) Core dataclasses (ChunkRecord, EntityItem, SearchHit, etc.)
│   ├── indexer.py                 # (277L) DocumentIndexer (full index + SHA-256 incremental update)
│   ├── data_artifacts.py          # (155L) Manages .data/<scope>/{hashes.json, README.md, LICENSE}
│   ├── estimator.py               # (1067L) Read-only `doc_rag check` workload & time estimator
│   ├── mcp_server.py              # (147L) MCP server (6 tools, mcp 1.x & 2.x compatible)
│   ├── converters/
│   │   ├── base.py                # (139L) SHA-256 hashing, discovery, location/image HTML markers, slugs
│   │   ├── pipeline.py            # (143L) Dispatches by extension + runs LLM OCR tool calls on images
│   │   ├── pdf_converter.py       # (301L) PyMuPDF text/table extraction + per-page scanned detection
│   │   ├── docx_converter.py      # (209L) python-docx + legacy .doc via soffice/antiword
│   │   ├── xlsx_converter.py      # (113L) openpyxl + legacy .xls via xlrd; GFM tables per sheet
│   │   ├── pptx_converter.py      # (276L) python-pptx slides/tables/charts/notes/images + legacy .ppt
│   │   └── text_converter.py      # (63L) .txt/.md passthrough + local Markdown image detection
│   ├── ocr/
│   │   └── paddle_ocr.py          # (995L) PaddleOCRService (RapidOCR default + PaddleOCR), spatial
│   │                              #        GFM table reconstruction, HTML->GFM, quality retry
│   ├── llm/
│   │   ├── client.py              # (541L) LLMClient (llama-server & llama-cpp-python) + EmbeddingClient
│   │   └── tools.py               # (338L) ImageOCRAgent (`ocr_parse_image` tool loop) + output validator
│   ├── kg/
│   │   ├── chunker.py             # (145L) Structure-aware Markdown chunker preserving line/char/loc
│   │   ├── extractor.py           # (899L) LLM + heuristic KG extraction with 4 throughput optimizations
│   │   └── store.py               # (637L) SQLite + sqlite-vec + FTS5 schema, CRUD, vector/graph queries
│   ├── search/
│   │   └── hybrid.py              # (197L) HybridSearchEngine (vector + FTS5 + KG RRF + LLM synthesis)
│   └── viewer/
│       ├── server.py              # (212L) Starlette + Uvicorn ASGI app & REST endpoints
│       ├── service.py             # (1161L) GraphDataService (read-only SQLite queries, communities, reader)
│       └── static/
│           ├── index.html         # (13.6 KB) doc-rag Lens SPA shell
│           ├── lens.css           # (29.1 KB) Styling
│           └── lens.js            # (89.4 KB) Canvas graph renderer (Galaxy/Platforms), Explore, Search
└── tests/                         # 8 test modules, 36 tests total
```

---

## 3. Core Architecture & Data Flows

### 3.1 Scoped Sibling Storage Layout (`config.py:apply_target_sibling_layout`)
When operating on `<parent>/<target_folder>` (unless overridden via `--data-dir`, `--db`, `--temp-dir`, or an explicit `--config` containing `[paths]`):
- Temp Markdown & images: `<parent>/.temp/<scope>/markdown/<slug>.md` and `<parent>/.temp/<scope>/assets/<slug>/...`
- Indexed outputs: `<parent>/.data/<scope>/`:
  - `knowledge_graph.db` — SQLite + `sqlite-vec` + `FTS5` database
  - `hashes.json` — SHA-256 manifest (`schema_version = "1"`)
  - `README.md` & `LICENSE` — auto-generated by `data_artifacts.py`
- `<scope>` is sanitized via `_resolve_target_scope()` (folder name, or file stem if indexing a single file). This allows indexing multiple sibling folders (e.g., `sample/data1`, `sample/data2`) without colliding.

### 3.2 Indexing & Incremental Update Pipeline (`indexer.py`)
1. **Discovery**: `discover_documents()` walks recursively, skipping dotfiles, Office lock files (`~$*`), and `DEFAULT_IGNORE_DIRS` (`.temp`, `.data`, `.doc_rag`, `.tools`, `.git`, `.venv`, etc.).
2. **Hash Check**: Computes SHA-256 per file (`compute_file_hash`); skips unchanged files unless `force=True`. `update_folder()` additionally prunes DB entries for files within the target folder that no longer exist on disk.
3. **Conversion (`converters/pipeline.py`)**:
   - Inserts HTML comment markers `<!-- doc_rag:loc label="..." -->` (pages/sheets/slides) and `<!-- doc_rag:image id="..." path="..." loc="..." -->`.
   - **PDFs (`pdf_converter.py`)**: Classifies each page via `classify_pdf_page()` as `text`, `image_only`, or `empty` (`scanned_page_min_chars=40`). Copyable text pages extract text/tables directly and skip image OCR by default (`extract_pdf_embedded_images=false`); only `image_only` pages render at `pdf_render_dpi=200` for OCR.
   - **Legacy `.doc`/`.ppt`**: Converts via LibreOffice (`soffice`/`libreoffice`) or `antiword` if installed.
4. **OCR via LLM Tool Calls (`llm/tools.py` + `ocr/paddle_ocr.py`)**:
   - `ImageOCRAgent` prompts the LLM with the `ocr_parse_image` OpenAI function schema (also supports inline `<tool_call>{...}</tool_call>` parsing for small GGUFs).
   - `PaddleOCRService` runs **RapidOCR** (`engine="rapidocr"`, default) or **PaddleOCR / PP-StructureV3** (`engine="paddleocr"`). Note: the class is named `PaddleOCRService` for backwards compatibility even though RapidOCR is the default engine.
   - `ocr_boxes_to_markdown()` reconstructs GFM tables spatially; `html_table_to_markdown()` converts HTML `<table>` blocks (resolving `colspan`/`rowspan`).
   - `assess_ocr_quality()` checks confidence (`min_confidence=0.82`) and triggers automatic quality retries (`rapidocr_server` / enhanced preprocessing / `paddleocr`).
   - `validate_llm_ocr_markdown()` checks for unclosed code fences, token recall `< 0.72`, severe truncation, or duplication loops; falls back to cleaned raw OCR (or optional `retry_llm_model`) if primary LLM corrupts output.
5. **Structure-Aware Chunking (`kg/chunker.py`)**:
   - Splits converted Markdown by `chunk_size=600`, `chunk_overlap=100`, never mixing different `doc_rag:loc` pages/sheets in one chunk.
   - Records `SourcePosition(file_path, file_name, page_or_sheet, section_title, start_line, end_line, char_start, char_end)` for exact citations.
6. **KG Extraction (`kg/extractor.py`)**:
   - Defaults to fast local heuristic KG extraction (`extract_kg_with_llm=False`, override with `--llm-kg`).
   - When `--llm-kg` is enabled, four built-in throughput optimizations apply:
     1. **Window batching**: merges up to `kg_batch_max_chunks=4` / `kg_batch_chars=3200` adjacent chunks into one LLM call while mapping entities/relations back to individual chunks.
     2. **Compact JSON tuple schema**: `{"e":[["Name","TYPE"]],"r":[["Source","RELATION","Target"]]}` with `response_format={"type":"json_schema", ...}` (`kg_max_tokens=384`). `LLMClient` automatically retries without `response_format` if a server returns HTTP 400.
     3. **Smart hybrid routing + SHA-256 content cache**: very short (`<140` chars) or dense table chunks route to `extract_kg_heuristic()`, and duplicate chunk texts reuse cached KG results.
     4. **Concurrency**: `ThreadPoolExecutor` (`kg_concurrency=0` → auto: `4` on CUDA `llama-server`, `1` on CPU or `llama-cpp-python`).
   - Falls back to `extract_kg_heuristic()` if `extract_kg_with_llm=False` or if the LLM is offline/fails.
7. **Embeddings (`llm/client.py:EmbeddingClient`)**:
   - Default provider: `llama-server` (`http://127.0.0.1:9993/v1`, `nomic-embed-text-v2-moe.Q8_0.gguf`, multilingual ~100 languages, 768d, 512-token context, `--pooling mean`), launched automatically alongside the chat LLM by `scripts/start_llama_server.{sh,ps1}`. Automatically applies `search_query: ` / `search_document: ` task prefixes and retries oversized inputs with truncation.
   - Falls back automatically to local `fastembed` (`nomic-ai/nomic-embed-text-v1.5-Q`, 768d, cached in `models/embeddings`) and deterministic `hash` if the embedding server is offline. Also supports `sentence-transformers`.
   - On a brand-new DB, `DocumentIndexer` adopts the embedding model's native dimension; on an existing DB, `KnowledgeGraphStore` locks `embedding_dim` to the value stored in `meta` to prevent vector dimension mismatches.

### 3.3 SQLite + `sqlite-vec` Schema (`kg/store.py`)
WAL mode + foreign keys enabled; `SCHEMA_VERSION = "1"`.
- **Relational tables**:
  - `meta(key PRIMARY KEY, value)` — stores `embedding_dim`, `schema_version`, `embedding_provider`, `embedding_model`
  - `documents(id, file_path UNIQUE, file_name, file_ext, file_hash, file_size, mtime, temp_md_path, indexed_at)`
  - `chunks(id, doc_id FK CASCADE, chunk_index, content, section_title, page_or_sheet, start_line, end_line, char_start, char_end, position_label)`
  - `entities(id, name, normalized_name UNIQUE, entity_type, description)`
  - `chunk_entities(chunk_id FK CASCADE, entity_id FK CASCADE, PRIMARY KEY)`
  - `relations(id, source_entity_id FK CASCADE, target_entity_id FK CASCADE, relation_type, description, weight, doc_id FK CASCADE, chunk_id FK CASCADE)`
- **Virtual tables**:
  - `vec_chunks USING vec0(embedding float[dim])` (rowid = `chunks.id`)
  - `vec_entities USING vec0(embedding float[dim])` (rowid = `entities.id`)
  - `fts_chunks USING fts5(content, section_title, file_name, position_label)` (rowid = `chunks.id`; `_safe_fts_query` strips English stopwords for ~8.7x faster BM25)
  - `fts_entities USING fts5(name, normalized_name, description)` (rowid = `entities.id`; auto-backfilled on existing DBs for `< 1 ms` `search_entities_by_text`)
- Deleting/re-upserting a document cleans `vec_chunks`, `fts_chunks`, cascading relational rows, and prunes orphan `entities` + `vec_entities` + `fts_entities`.

### 3.4 Hybrid Search (`search/hybrid.py`)
1. Embeds query (`embed_query`) when `vector_weight > 0` or `graph_weight > 0`.
2. Runs active retrieval signals (candidate pool `max(top_k * 3, 20)`):
   - Dense vector search on `vec_chunks` (`vector_weight = 0.67`, default)
   - Lexical BM25 search on `fts_chunks` (`fts_weight = 0.33`, default)
   - Optional KG seed match (text + `vec_entities`) → N-hop `expand_graph()` (`graph_hops = 1`, `graph_weight = 0.0` default — completely skipped when `graph_weight == 0` for ~45 ms retrieval)
3. Combines via weighted Reciprocal Rank Fusion (`rrf_k = 60`).
4. Synthesizes cited answer via `LLMClient.chat(temperature=0.1)` (with thinking disabled by default via `enable_thinking=False`), or falls back to extractive top passage if `--no-llm` or server offline.

### 3.5 CLI Commands (`cli.py`)
| Command | Purpose |
|---|---|
| `index <folder>` | Full/incremental index (`--force`, `--no-ocr`, `--no-llm-kg`, `--kg-workers`, `--device`, path overrides) |
| `check <folder>` | Read-only workload inspection & time estimation (`--probe/--no-probe`, `--all`, `--json`) |
| `update <folder>` | Hash-based incremental update + delete pruning (`--keep-deleted`) |
| `search <query>` / `hybrid-search <query>` | Hybrid search (`--target`, `--data-dir`, `--db`, `--top-k`, `--no-llm`, `--json`) |
| `view [path]` | Launch doc-rag Lens web viewer (`--host`, `--port 9749`, `--open/--no-open`) |
| `serve-mcp` | Start MCP server (`--transport stdio\|streamable-http\|sse`, `--host`, `--port 8765`) |
| `status` | Print DB metadata, counts, and indexed document list |
| `convert <folder>` | Standalone conversion to `.temp/` Markdown (`--ocr/--no-ocr`) |
| `ocr <image>` | Standalone OCR of one image to GFM Markdown (`--engine`, `-o`) |
| `init` | Generate starter `doc_rag.toml` (`--device cpu\|cuda`, `--force`) |
| `doctor` | Check `sqlite-vec`, `llama-server`, `fastembed`, CUDA, RapidOCR, PaddleOCR, LibreOffice/antiword |

### 3.6 MCP Server (`mcp_server.py`)
Supports both `mcp >= 2.0` (`MCPServer`) and `mcp 1.x` (`FastMCP`). Exposes 6 tools:
1. `hybrid_search(query, top_k=8, synthesize_answer=True)`
2. `search_knowledge_graph(entity_query, hops=1)`
3. `get_chunk_context(chunk_id, window=1)`
4. `list_indexed_documents()`
5. `get_index_stats()`
6. `ocr_image_to_markdown(image_path, prefer_markdown_table=True)`

### 3.7 Web Viewer — doc-rag Lens (`viewer/`)
Starlette + Uvicorn server (default `http://127.0.0.1:9749`), read-only `GraphDataService` with deterministic weighted label-propagation community detection:
- `GET /` — Static SPA (`static/index.html`, `lens.css`, `lens.js`)
- `GET /api/meta` — Counts, entity/relation type histograms, DB stats
- `GET /api/graph` — Filtered entity + document graph (`include_docs`, `doc_id`, `entity_type`, `relation_type`, `max_nodes`)
- `GET /api/entities/{entity_id}` & `/api/entities/{entity_id}/expand` — Node inspector & N-hop expansion
- `GET /api/documents`, `/api/documents/{doc_id}/content`, `/api/documents/{doc_id}/raw` — File listing, converted/source text reader with line anchors, raw file download/inline preview
- `GET /api/chunks/{chunk_id}?window=1` — Chunk + neighboring context
- `GET /api/architecture` — Graph diagnostics & health metrics
- `GET /api/search?q=...&mode=lexical|hybrid&synthesize=false` — Live search from UI

`resolve_view_db_path()` in `cli.py` accepts a DB file, `.data/<scope>` dir, parent `.data/` container (picks most recently modified scoped DB), indexed target folder (resolves sibling `.data/<scope>`), or falls back to scanning `./` and `./.data/`.

---

## 4. Configuration & Runtime Conventions

Config loads in order: `AppConfig` defaults → TOML (`--config` or `./doc_rag.toml` if present) → `DOC_RAG_*` env vars → CLI flags.

### Key Environment Variables (`config.py:_apply_env_overrides`)
- Paths: `DOC_RAG_TEMP_DIR`, `DOC_RAG_DATA_DIR`, `DOC_RAG_DB_PATH`, `DOC_RAG_HASH_FILE`
- LLM: `DOC_RAG_LLM_BACKEND`, `DOC_RAG_LLM_BASE_URL`, `DOC_RAG_LLM_MODEL`, `DOC_RAG_LLM_MODEL_PATH`, `DOC_RAG_DEVICE` (also propagates to `ocr.device` if `DOC_RAG_OCR_DEVICE` unset)
- Embeddings: `DOC_RAG_EMBEDDING_PROVIDER`, `DOC_RAG_EMBEDDING_BASE_URL`, `DOC_RAG_EMBEDDING_MODEL`, `DOC_RAG_FASTEMBED_MODEL`, `DOC_RAG_EMBEDDING_CACHE_DIR`
- OCR: `DOC_RAG_OCR_ENGINE`, `DOC_RAG_OCR_DEVICE`, `DOC_RAG_OCR_LANG`, `DOC_RAG_OCR_RETRY_ENGINE`, `DOC_RAG_OCR_RETRY_LLM_MODEL`, `DOC_RAG_OCR_RETRY_LLM_BASE_URL`
- Indexing: `DOC_RAG_KG_CONCURRENCY`, `DOC_RAG_KG_BATCH_CHARS`

### Important Hardware & Script Details
- **MiniCPM5 on `llama.cpp`**: Always pass `--min-p 0.0` and `--reasoning off` (configured by default in `LLMConfig` with `enable_thinking=False` and in `start_llama_server.{sh,ps1}`) to prevent repetition loops and thinking-token budget exhaustion.
- **`start_llama_server.{sh,ps1}` defaults**: Starts two servers — Chat LLM on port `9992` (`MiniCPM5-2B-Q4_K_M`, `--reasoning off`, `--jinja`, `--cache-prompt`, `-fa on`) and dedicated Embedding server on port `9993` (`nomic-embed-text-v2-moe.Q8_0`, `--embedding --pooling mean -ub 512`).
  - `cpu`: LLM `-ngl 0 -np 1 -c 8192 -ctk q4_0 -ctv q4_0`; Embed `-ngl 0 -np 2 -c 1024 -b 512 -ub 512`
  - `cuda` / `vulkan`: LLM `-ngl 99 -np 4 -c 16384 -ctk q8_0 -ctv q8_0`; Embed `-ngl 99 -np 4 -c 2048 -b 512 -ub 512` (`CUDA_VERSION=13` default)
- **Corporate Proxies / Root CA**: `setup_rag.sh`, `doc_rag.sh`, and `start_llama_server.sh` automatically detect system CA bundles (`/etc/ssl/certs/ca-certificates.crt`, etc.) and export `SSL_CERT_FILE`, `REQUESTS_CA_BUNDLE`, `CURL_CA_BUNDLE`, and `UV_NATIVE_TLS=true`.
- **PaddlePaddle CPU Crash Workaround**: `doc_rag.sh`, `doc_rag.bat`, and `setup_rag.sh` default `PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT=0` and `FLAGS_use_mkldnn=0` to avoid PaddlePaddle 3.3.x PIR/oneDNN crashes on Linux/Debian 13.

---

## 5. Testing & Developer Gotchas

### Running Tests
```bash
.venv/bin/pytest           # Run full suite (36 tests)
.venv/bin/pytest -k viewer # Run targeted subset
```

### Test Inventory (`tests/`)
| Test File | Tests | Coverage |
|---|---|---|
| `test_converters.py` | 8 | PDF text/image-only/mixed classification, DOCX, XLSX, MD, PPTX, legacy PPT |
| `test_estimator_and_check.py` | 5 | Duration/byte formatters, read-only `check`, hash skipping/`--force`, live LLM probe, CLI table/JSON |
| `test_indexer_and_update.py` | 3 | Full index + hash update + prune lifecycle, CLI end-to-end, port 9992 & sibling layout |
| `test_kg_optimizations.py` | 8 | Compact/verbose JSON parsing, chunk batching & overlap dedup, smart routing & cache, parallel workers, HTTP 400 `response_format` fallback, end-to-end & estimator integration |
| `test_kg_store_and_hybrid_search.py` | 1 | SQLite + `sqlite-vec` + FTS5 + KG hybrid search returning exact file & position |
| `test_llm_ocr_tool_call.py` | 2 | LLM `ocr_parse_image` tool loop, truncation detection & fallback to clean raw OCR |
| `test_ocr_table_parser.py` | 6 | HTML `colspan`/`rowspan` → GFM, box-to-table layout, RapidOCR default engine, post-processing dedup, low-confidence quality retry |
| `test_viewer.py` | 3 | `GraphDataService`, file reader fallbacks, Starlette API & static UI, `view` DB path resolution |

### Key Gotchas for Agents Editing This Repo
1. **Sibling Layout vs `--config`**: In `cli.py:_load_cfg()`, if a user passes `--config` whose TOML text contains `[paths]`, sibling layout is disabled and the config's `[paths]` are used instead. Without `[paths]` (or without `--config`), sibling `.temp/<scope>` & `.data/<scope>` layout is applied automatically.
2. **Embedding Dimension Lock**: Once `knowledge_graph.db` is created, `meta.embedding_dim` is fixed. Switching to an embedding model with a different dimension requires deleting/rebuilding the DB (or indexing to a new `--data-dir`).
3. **Class Naming Legacy**: `doc_rag.ocr.PaddleOCRService` (in `ocr/paddle_ocr.py`) handles **both** RapidOCR (default) and PaddleOCR. Keep exports in `ocr/__init__.py` backwards-compatible if refactoring.
4. **Gitignore Boundaries**: Never commit `doc_rag.toml`, `.temp/`, `.data/`, `.tools/`, `models/`, or `sample/`. Update `doc_rag.toml.example` and `cli.py:cmd_init()` together whenever adding new config fields to `config.py`.
5. **MCP v1/v2 Dual Support**: `mcp_server.py` checks `_IS_MCP_V2` because `mcp>=1.6.0` may resolve to 1.x (`FastMCP`) or 2.x (`MCPServer`), which pass `host`/`port` in different places (`__init__` vs `.run()`).
