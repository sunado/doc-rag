# Agents.md — Codebase Reference & Current Status

This document captures the architecture, module map, data flows, configuration, testing, and current repository status for **doc-rag** so agents and developers can work effectively without rescanning the entire project.

---

## 1. Project Snapshot & Current Status

- **Package**: `doc-rag` `v0.1.0` (`pyproject.toml`, Hatchling build backend, Python `>=3.10`, source root `src/doc_rag/`).
- **Entrypoints**: `doc-rag` and `doc_rag` (`doc_rag.cli:app`), plus top-level shell wrappers `./doc_rag` → `scripts/doc_rag.sh` and `doc_rag.bat` → `scripts/doc_rag.bat`.
- **Git State**: `main` branch (`6ddb2bc` `optimze kg` + per-DB auto-linked KG & doc updates).
- **Test Status**: **49 / 49 tests passing** (`.venv/bin/pytest -q`, ~4.8s). All unit/integration tests run offline using temporary directories and mocked/local backends where appropriate.
- **Local Workspace Artifacts (gitignored)**:
  - `.venv/` — installed local virtualenv with dev + OCR + optional GLiNER2 deps
  - `.tools/llama.cpp/` — prebuilt `llama-server` binaries (`cuda/`, `vulkan/`, etc.)
  - `models/MiniCPM5-2B-Q4_K_M.gguf` — default 4-bit GGUF chat LLM (~1.5 GB)
  - `models/harrier-oss-v1-270M-Q8_0.gguf` — default multilingual GGUF embedding model (`640d`, 94+ langs, ~285 MB)
  - `models/embeddings/` — cached FastEmbed ONNX fallback model (`nomic-ai/nomic-embed-text-v1.5-Q`)
  - `doc_rag.toml` — local runtime config (gitignored; template is `doc_rag.toml.example`)
  - `sample/` — local sample datasets (`data1/`–`data4/`) for manual testing (gitignored)

### Recent Feature Milestones (from git history)
1. `b8242a1` `init` — Core CLI, converters, sqlite-vec KG store, hybrid search, MCP server, setup/launcher scripts.
2. `eb4506f`..`b9301dc` — Setup fixes, custom OS Root CA support behind proxies, reliable binary/model download logic.
3. `acf66e8` `fix pdf parse` — Per-page PDF type classification (`text` vs `image_only` vs `empty`) so text PDFs skip unnecessary rasterization/OCR.
4. `e3f7ea0` `update engine` — Switched default OCR to **RapidOCR (ONNX Runtime)**, added `.pptx`/`.ppt` converter, added read-only `doc_rag check` estimator.
5. `8f3ae39` `add view` — Added **doc-rag Lens** (`doc_rag view`), a Starlette + Uvicorn web UI with interactive graph & file reader.
6. `1ee0a16` `optimize kg index` — Added 4 KG indexing optimizations (chunk batching, compact JSON tuple schema + `json_schema` enforcement, smart heuristic routing + SHA-256 content cache, multi-worker concurrency) and GPU KV cache / parallel slot tuning in `start_llama_server`.
7. `b9b9d0f` `update structure` — Scoped sibling `.temp/<folder>` & `.data/<folder>` layout, local FastEmbed fallback, OCR markdown post-processing, quality assessment & retry, and LLM OCR output validation.
8. `47cce89`..`8d698e7` — Defaulted Stage-1 indexing to fast non-LLM heuristic KG (`--llm-kg` opt-in), added `fts_entities` virtual table, stopword-stripped BM25, and IDF-damped/hub-suppressed `expand_graph()`.
9. `60809dd` `update embbeded model` — Added dedicated embedding `llama-server` on port `9993` in `start_llama_server.{sh,ps1}` and `scripts/bench_open_ragbench.py`.
10. `9ceee61` `support ja` — Added pluggable language rule TOMLs (`src/doc_rag/kg/languages/{en,ja}.toml`) with auto-detection, Japanese heuristic KG extraction, and bilingual EN+JA FTS5 / OCR support.
11. `f6ab2e3` `add link command` — Added Stage-2 `doc_rag link` powered by **GLiNER2.5** (`fastino/gliner2.5-multi-v1`) with `CJKTokenSplitter`, incremental `link_fp:<doc_id>` fingerprinting, and atomic `replace_document_kg()`.
12. `8e5ec8e` `change to harrier-oss` — Switched default embedding server to **`microsoft/harrier-oss-v1-270m`** (`640d`, `--pooling last`, asymmetric `Instruct:` query prefix, overlapping sub-window mean-pooling on overflow), updated chunker to `chunk_size=2000`/`chunk_overlap=250` with GFM table-header repetition, and switched Hybrid+KG to non-destructive KG-as-support fusion with chunk-seeded KG expansion.
13. `6ddb2bc` `optimze kg` + per-DB auto-linked KG — Added full-chunk overlapping GLiNER2 windows, table-heavy window entity-only routing (`skip_table_relations=true`), entity hygiene & semantic relation type/footnote guards (`relation_threshold=0.62`, `v2` fingerprint), triple deduplication, and automatic per-DB KG activation (`auto_enable_linked_graph=true`, `linked_graph_weight=0.15`) only when `doc_rag link` has been run.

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
│   ├── start_llama_server.sh      # (494L) Linux launcher for LLM (:9992) + harrier-oss embed (:9993)
│   ├── start_llama_server.ps1     # (253L) Windows PowerShell launcher for LLM (:9992) + embed (:9993)
│   ├── doc_rag.sh                 # Linux CLI wrapper (activates local .venv, sets MKLDNN=0 & CA env)
│   ├── doc_rag.bat                # Windows CLI wrapper
│   └── bench_open_ragbench.py     # Open RAG Bench retrieval & end-to-end RAG benchmark harness
├── src/doc_rag/
│   ├── __init__.py                # Package version (__version__ = "0.1.0")
│   ├── __main__.py                # `python -m doc_rag` entrypoint
│   ├── cli.py                     # (1192L) Typer + Rich CLI (13 commands, incl. `link`)
│   ├── config.py                  # (361L) Pydantic config models, TOML + env loader, sibling layout
│   ├── models.py                  # (200L) Core dataclasses (ChunkRecord, EntityItem, LinkSummary, SearchHit)
│   ├── indexer.py                 # (277L) DocumentIndexer (full index + SHA-256 incremental update)
│   ├── data_artifacts.py          # (155L) Manages .data/<scope>/{hashes.json, README.md, LICENSE}
│   ├── estimator.py               # (1070L) Read-only `doc_rag check` workload & time estimator
│   ├── mcp_server.py              # (341L) MCP server (6 tools, compact results by default, mcp 1.x & 2.x compatible)
│   ├── converters/
│   │   ├── base.py                # (139L) SHA-256 hashing, discovery, location/image HTML markers, slugs
│   │   ├── pipeline.py            # (143L) Dispatches by extension + runs LLM OCR tool calls on images
│   │   ├── pdf_converter.py       # (301L) PyMuPDF text/table extraction + per-page scanned detection
│   │   ├── docx_converter.py      # (209L) python-docx + legacy .doc via soffice/antiword
│   │   ├── xlsx_converter.py      # (113L) openpyxl + legacy .xls via xlrd; GFM tables per sheet
│   │   ├── pptx_converter.py      # (276L) python-pptx slides/tables/charts/notes/images + legacy .ppt
│   │   └── text_converter.py      # (63L) .txt/.md passthrough + local Markdown image detection
│   ├── ocr/
│   │   └── paddle_ocr.py          # (1075L) PaddleOCRService (RapidOCR default + PaddleOCR), spatial
│   │                              #         GFM table reconstruction, HTML->GFM, EN/JA quality retry
│   ├── llm/
│   │   ├── client.py              # (719L) LLMClient + EmbeddingClient (harrier-oss / FastEmbed / hash)
│   │   └── tools.py               # (379L) ImageOCRAgent (`ocr_parse_image` tool loop) + output validator
│   ├── kg/
│   │   ├── chunker.py             # (201L) Structure-aware chunker (2000c, GFM table-header repetition)
│   │   ├── extractor.py           # (1134L) Stage-1 LLM + multilingual heuristic KG extraction
│   │   ├── linker.py              # (1096L) Stage-2 `doc_rag link` (GLiNER2.5 windowed + quality guards)
│   │   ├── store.py               # (1048L) SQLite + sqlite-vec + FTS5 schema, CRUD, IDF graph expansion
│   │   └── languages/             # Pluggable language rules (`__init__.py`, `en.toml`, `ja.toml`)
│   ├── search/
│   │   └── hybrid.py              # (292L) HybridSearchEngine (Vector+FTS5+auto-linked KG RRF + synthesis)
│   └── viewer/
│       ├── server.py              # (212L) Starlette + Uvicorn ASGI app & REST endpoints
│       ├── service.py             # (1161L) GraphDataService (read-only SQLite queries, communities, reader)
│       └── static/
│           ├── index.html         # (13.6 KB) doc-rag Lens SPA shell
│           ├── lens.css           # (29.1 KB) Styling
│           └── lens.js            # (89.4 KB) Canvas graph renderer (Galaxy/Platforms), Explore, Search
└── tests/                         # 8 test modules, 49 tests total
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
   - Splits converted Markdown by `chunk_size=2000`, `chunk_overlap=250`, never mixing different `doc_rag:loc` pages/sheets in one chunk.
   - Repeats GFM Markdown table header + separator blocks on split continuation chunks (skipping row-duplicating overlap inside split tables) so table chunks remain self-contained for vector, FTS, KG, and LLM queries.
   - Records `SourcePosition(file_path, file_name, page_or_sheet, section_title, start_line, end_line, char_start, char_end)` for exact citations.
6. **Stage-1 KG Extraction (`kg/extractor.py` + `kg/languages/`)**:
   - Defaults to fast local multilingual heuristic KG extraction (`extract_kg_with_llm=False`, override with `--llm-kg`), driven by pluggable `en.toml` / `ja.toml` language rule configs (`kg_languages=["auto"]`, optional custom `kg_language_rules_dir`).
   - When `--llm-kg` is enabled, four built-in throughput optimizations apply:
     1. **Window batching**: merges up to `kg_batch_max_chunks=4` / `kg_batch_chars=3200` adjacent chunks into one LLM call while mapping entities/relations back to individual chunks.
     2. **Compact JSON tuple schema**: `{"e":[["Name","TYPE"]],"r":[["Source","RELATION","Target"]]}` with `response_format={"type":"json_schema", ...}` (`kg_max_tokens=384`). `LLMClient` automatically retries without `response_format` if a server returns HTTP 400.
     3. **Smart hybrid routing + SHA-256 content cache**: very short (`<140` chars) or dense table chunks route to `extract_kg_heuristic()`, and duplicate chunk texts reuse cached KG results.
     4. **Concurrency**: `ThreadPoolExecutor` (`kg_concurrency=0` → auto: `4` on CUDA `llama-server`, `1` on CPU or `llama-cpp-python`).
   - Falls back to `extract_kg_heuristic()` if `extract_kg_with_llm=False` or if the LLM is offline/fails.
7. **Stage-2 Semantic KG Linking (`kg/linker.py` — `doc_rag link`)**:
   - Refines entities and semantic relations on top of already-indexed chunks without re-converting documents, re-running OCR, or re-embedding chunks. Supports `gliner2` (default: `fastino/gliner2.5-multi-v1` with `CJKTokenSplitter`), `llm`, and `heuristic` backends.
   - Uses full-chunk overlapping windows (`window_chars=950`, `overlap_chars=120`, `max_windows=3`) to cover `2000`-char chunks cleanly, and routes dense Markdown table windows (`>=45%` table lines) to an entity-only schema (`skip_table_relations=true`) to prevent cross-column hallucinations.
   - Applies entity hygiene (parenthetical abbreviation stripping, pre+post unbalanced-paren truncation, vertical-PDF single-char CJK space collapsing, OCR/numeric/footnote rejection), semantic relation type-compatibility & Japanese compilation-footnote guards (`threshold=0.45`, `relation_threshold=0.62`, `endpoint_min_confidence=0.45`), and ORG-aware deterministic abbreviation extraction.
   - Tracks per-document `link_fp:<doc_id>` (`v2`) plus DB-level `kg_linker_backend` / `kg_linker_model` in `meta` for incremental skipping (`--force` to rebuild).
8. **Embeddings (`llm/client.py:EmbeddingClient`)**:
   - Default provider: `llama-server` (`http://127.0.0.1:9993/v1`, **`microsoft/harrier-oss-v1-270m`** / `harrier-oss-v1-270M-Q8_0.gguf`, 94+ languages incl. EN & JA, `640d`, 32K trained context, `--pooling last`), launched automatically alongside the chat LLM by `scripts/start_llama_server.{sh,ps1}`. Automatically applies asymmetric `Instruct:` query prefixes (passages unprefixed) and handles oversized inputs via overlapping sub-window mean-pooling.
   - Falls back automatically to local `fastembed` (`nomic-ai/nomic-embed-text-v1.5-Q`, 768d, cached in `models/embeddings`) and deterministic `hash` if the embedding server is offline. Also supports `sentence-transformers`.
   - On a brand-new DB, `DocumentIndexer` live-probes `/v1/embeddings` (`resolve_dimension()`) to adopt the loaded model's native dimension; on an existing DB, `KnowledgeGraphStore` locks `embedding_dim` to `meta.embedding_dim`.

### 3.3 SQLite + `sqlite-vec` Schema (`kg/store.py`)
WAL mode + foreign keys enabled; `SCHEMA_VERSION = "1"`.
- **Relational tables**:
  - `meta(key PRIMARY KEY, value)` — stores `embedding_dim`, `schema_version`, `embedding_provider`, `embedding_model`, plus Stage-2 link state (`kg_linker_backend`, `kg_linker_model`, `link_fp:<doc_id>`)
  - `documents(id, file_path UNIQUE, file_name, file_ext, file_hash, file_size, mtime, temp_md_path, indexed_at)`
  - `chunks(id, doc_id FK CASCADE, chunk_index, content, section_title, page_or_sheet, start_line, end_line, char_start, char_end, position_label)`
  - `entities(id, name, normalized_name UNIQUE, entity_type, description)`
  - `chunk_entities(chunk_id FK CASCADE, entity_id FK CASCADE, PRIMARY KEY)`
  - `relations(id, source_entity_id FK CASCADE, target_entity_id FK CASCADE, relation_type, description, weight, doc_id FK CASCADE, chunk_id FK CASCADE)`
- **Virtual tables**:
  - `vec_chunks USING vec0(embedding float[dim])` (rowid = `chunks.id`)
  - `vec_entities USING vec0(embedding float[dim])` (rowid = `entities.id`)
  - `fts_chunks USING fts5(content, section_title, file_name, position_label)` (rowid = `chunks.id`; `_safe_fts_query` handles EN+JA tokenization & stopword stripping)
  - `fts_entities USING fts5(name, normalized_name, description)` (rowid = `entities.id`; auto-backfilled on existing DBs for `< 1 ms` `search_entities_by_text`)
- Deleting/re-upserting a document (`_delete_document_in_tx`) cleans `vec_chunks`, `fts_chunks`, cascading relational rows, prunes orphan `entities` + `vec_entities` + `fts_entities`, removes `link_fp:<doc_id>`, and clears `kg_linker_backend` / `kg_linker_model` if no linked documents remain.
- `expand_graph()` uses IDF / `sqrt(df)` damping, mega-hub suppression, and deduplicates returned triples by `(src_id, relation_type, tgt_id)`.

### 3.4 Hybrid Search (`search/hybrid.py`)
1. Resolves effective KG weight via `_effective_graph_weight()`:
   - If `graph_weight > 0`, uses explicit `graph_weight`.
   - Else if `auto_enable_linked_graph = True` and DB `meta["kg_linker_backend"]` is set (i.e. `doc_rag link` has been run on that DB), automatically uses `linked_graph_weight` (`0.15`).
   - Else returns `0.0` (skips KG completely on unlinked DBs).
2. Embeds query (`embed_query`) when `vector_weight > 0` or `eff_graph_weight > 0`.
3. Runs active retrieval signals (candidate pool `max(top_k * 3, 20)`):
   - Dense vector search on `vec_chunks` (`vector_weight = 0.67`, default)
   - Lexical BM25 search on `fts_chunks` (`fts_weight = 0.33`, default)
   - Optional KG seed match (text + `vec_entities` + chunk-seeded entities from top-3 primary hits) → N-hop `expand_graph()` (`graph_hops = 1`)
4. Combines via **non-destructive KG-as-support RRF** (`rrf_k = 60`) so KG corroborates/bridges without displacing strong Vector+FTS hits (or uses pure KG RRF when Vector & FTS are both disabled).
5. Deduplicates KG triples in the prompt and synthesizes a cited answer via `LLMClient.chat(temperature=0.1)` (`enable_thinking=False`), or falls back to extractive top passage if `--no-llm` or server offline.

### 3.5 CLI Commands (`cli.py`)
| Command | Purpose |
|---|---|
| `index <folder>` | Full/incremental index (`--force`, `--no-ocr`, `--llm-kg`/`--no-llm-kg`, `--kg-workers`, `--device`, path overrides) |
| `link <folder>` | Stage-2 semantic KG linking (`--backend gliner2\|llm\|heuristic`, `--model`, `--device`, `--threshold`, `--relation-threshold`, `--batch-size`, `--force`, `--file`) |
| `check <folder>` | Read-only workload inspection & time estimation (`--probe/--no-probe`, `--all`, `--json`) |
| `update <folder>` | Hash-based incremental update + delete pruning (`--keep-deleted`) |
| `search <query>` / `hybrid-search <query>` | Hybrid search (`--target`, `--data-dir`, `--db`, `--top-k`, `--no-llm`, `--json`) |
| `view [path]` | Launch doc-rag Lens web viewer (`--host`, `--port 9749`, `--open/--no-open`) |
| `serve-mcp` | Start MCP server (`--transport stdio\|streamable-http\|sse`, `--host`, `--port 8765`) |
| `status` | Print DB metadata, counts, and indexed document list |
| `convert <folder>` | Standalone conversion to `.temp/` Markdown (`--ocr/--no-ocr`) |
| `ocr <image>` | Standalone OCR of one image to GFM Markdown (`--engine`, `-o`) |
| `init` | Generate starter `doc_rag.toml` (`--device cpu\|cuda`, `--force`) |
| `doctor` | Check `sqlite-vec`, `llama-server`, `fastembed`, `gliner2`, CUDA, RapidOCR, PaddleOCR, LibreOffice/antiword |

### 3.6 MCP Server (`mcp_server.py`)
Supports both `mcp >= 2.0` (`MCPServer`) and `mcp 1.x` (`FastMCP`). **Compact results by default** (`[mcp] compact = true`, env `DOC_RAG_MCP_COMPACT`): data tools are registered with `structured_output=False` and return minified JSON text, so results are not serialized with `indent=2` nor echoed into `structuredContent`. Every data tool accepts `compact=False` per call for the verbose payload. Exposes 6 tools:
1. `hybrid_search(query, top_k=5, synthesize_answer=False, include_full_content=False, snippet_chars=None, compact=None)` — compact: ready-to-cite Markdown passages (`HybridSearchResponse.to_markdown()`, avoiding JSON/`snippet`/`truncated`/line-range bait so coding harnesses like VS Code Copilot answer in 1 turn) using an adaptive rank-weighted budget (`top_snippet_chars=1150`, `snippet_chars=380`, `compact_max_total_chars=2600`) and deduplicated `Sources:` footer with zero local LLM latency; when `synthesize_answer=True`, returns the synthesized answer plus short citations (`160` chars). Verbose (`compact=False`): full `HybridSearchResponse.to_dict()` (full chunk text, position fields, rank signals, KG context)
2. `search_knowledge_graph(entity_query, hops=1, compact=None)` — compact: entities as `Name (TYPE)`, relations as `Source -[REL]-> Target #chunk_id` (generic descriptions dropped), `files` map + `locations` with short `pos`
3. `get_chunk_context(chunk_id, window=0, compact=None)` — returns the requested chunk without duplicating it inside `neighbor_chunks`; compact uses short `pos` (`Page 29, L610-653`)
4. `list_indexed_documents(compact=None)` — compact: common `root` + relative `file` + `chunks` (hashes, sizes, temp paths, timestamps only in verbose)
5. `get_index_stats(compact=None)`
6. `ocr_image_to_markdown(image_path, prefer_markdown_table=True)`

Measured on `sample/data1` (o200k tokens, previous dict output → compact default): `search_knowledge_graph` 1,984 → 841, `list_indexed_documents` 1,766 → 214, `hybrid_search` 992 → 886, `hybrid_search(synthesize_answer=True)` 749 → 562, `get_chunk_context` 432 → 403.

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
- LLM: `DOC_RAG_LLM_BACKEND`, `DOC_RAG_LLM_BASE_URL`, `DOC_RAG_LLM_MODEL`, `DOC_RAG_LLM_MODEL_PATH`, `DOC_RAG_LLM_ENABLE_THINKING`, `DOC_RAG_DEVICE` (also propagates to `ocr.device` if `DOC_RAG_OCR_DEVICE` unset)
- Embeddings: `DOC_RAG_EMBEDDING_PROVIDER`, `DOC_RAG_EMBEDDING_BASE_URL`, `DOC_RAG_EMBEDDING_MODEL`, `DOC_RAG_FASTEMBED_MODEL`, `DOC_RAG_EMBEDDING_CACHE_DIR`
- OCR: `DOC_RAG_OCR_ENGINE`, `DOC_RAG_OCR_DEVICE`, `DOC_RAG_OCR_LANG`, `DOC_RAG_OCR_RETRY_ENGINE`, `DOC_RAG_OCR_RETRY_LLM_MODEL`, `DOC_RAG_OCR_RETRY_LLM_BASE_URL`
- Indexing: `DOC_RAG_KG_CONCURRENCY`, `DOC_RAG_KG_BATCH_CHARS`, `DOC_RAG_KG_LANGUAGES`, `DOC_RAG_KG_LANGUAGE_RULES_DIR`
- Linking: `DOC_RAG_LINK_BACKEND`, `DOC_RAG_LINK_MODEL`, `DOC_RAG_LINK_DEVICE`, `DOC_RAG_LINK_THRESHOLD`, `DOC_RAG_LINK_BATCH_SIZE`
- Search: `DOC_RAG_SEARCH_GRAPH_WEIGHT`, `DOC_RAG_SEARCH_AUTO_ENABLE_LINKED_GRAPH`, `DOC_RAG_SEARCH_LINKED_GRAPH_WEIGHT`

### Important Hardware & Script Details
- **MiniCPM5 on `llama.cpp`**: Always pass `--min-p 0.0` and `--reasoning off` (configured by default in `LLMConfig` with `enable_thinking=False` and in `start_llama_server.{sh,ps1}`) to prevent repetition loops and thinking-token budget exhaustion.
- **`start_llama_server.{sh,ps1}` defaults**: Starts two servers — Chat LLM on port `9992` (`MiniCPM5-2B-Q4_K_M`, `--reasoning off`, `--jinja`, `--cache-prompt`, `-fa on`) and dedicated Embedding server on port `9993` (`harrier-oss-v1-270M-Q8_0.gguf`, `--embedding`, auto-selected `--pooling last` for Harrier/Qwen3, `cls` for BGE-M3, `mean` otherwise).
  - `cpu`: LLM `-ngl 0 -np 1 -c 8192 -ctk q4_0 -ctv q4_0`; Embed `-ngl 0 -np 2 -c 4096 -ub 2048`
  - `cuda` / `vulkan`: LLM `-ngl 99 -np 4 -c 16384 -ctk q8_0 -ctv q8_0`; Embed `-ngl 99 -np 4 -c 8192 -ub 2048` (`CUDA_VERSION=13` default)
- **Corporate Proxies / Root CA**: `setup_rag.sh`, `doc_rag.sh`, and `start_llama_server.sh` automatically detect system CA bundles (`/etc/ssl/certs/ca-certificates.crt`, etc.) and export `SSL_CERT_FILE`, `REQUESTS_CA_BUNDLE`, `CURL_CA_BUNDLE`, and `UV_NATIVE_TLS=true`.
- **PaddlePaddle CPU Crash Workaround**: `doc_rag.sh`, `doc_rag.bat`, and `setup_rag.sh` default `PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT=0` and `FLAGS_use_mkldnn=0` to avoid PaddlePaddle 3.3.x PIR/oneDNN crashes on Linux/Debian 13.

---

## 5. Testing & Developer Gotchas

### Running Tests
```bash
.venv/bin/pytest           # Run full suite (53 tests)
.venv/bin/pytest -k viewer # Run targeted subset
```

### Test Inventory (`tests/`)
| Test File | Tests | Coverage |
|---|---|---|
| `test_converters.py` | 8 | PDF text/image-only/mixed classification, DOCX, XLSX, MD, PPTX, legacy PPT |
| `test_estimator_and_check.py` | 5 | Duration/byte formatters, read-only `check`, hash skipping/`--force`, live LLM probe, CLI table/JSON |
| `test_indexer_and_update.py` | 4 | Full index + hash update + prune lifecycle, CLI end-to-end, port 9992 & sibling layout, FastEmbed/harrier dim handling |
| `test_kg_optimizations.py` | 11 | Compact/verbose JSON parsing, chunk batching & dedup, smart routing & cache, parallel workers, HTTP 400 fallback, Stage-2 GLiNER2 linking & quality guards (windowing, table-relation suppression, hygiene, type/footnote gates) |
| `test_kg_store_and_hybrid_search.py` | 11 | SQLite + `sqlite-vec` + FTS5 + KG hybrid search, heuristic noise filtering, IDF hub damping, EN/JA rules, harrier prefix + table-header chunking, per-DB auto-linked KG & re-index reset, compact-by-default MCP tool payloads |
| `test_llm_ocr_tool_call.py` | 3 | LLM `ocr_parse_image` tool loop, truncation fallback, offline LLM direct OCR fallback |
| `test_ocr_table_parser.py` | 7 | HTML `colspan`/`rowspan` → GFM, box-to-table layout, RapidOCR default engine, post-processing dedup, low-confidence retry, mixed EN/JA OCR scoring |
| `test_viewer.py` | 3 | `GraphDataService`, file reader fallbacks, Starlette API & static UI, `view` DB path resolution |

### Key Gotchas for Agents Editing This Repo
1. **Sibling Layout vs `--config`**: In `cli.py:_load_cfg()`, if a user passes `--config` whose TOML text contains `[paths]`, sibling layout is disabled and the config's `[paths]` are used instead. Without `[paths]` (or without `--config`), sibling `.temp/<scope>` & `.data/<scope>` layout is applied automatically.
2. **Embedding Dimension Lock**: Once `knowledge_graph.db` is created, `meta.embedding_dim` is fixed (`640` for `harrier-oss-v1-270m`). Switching to an embedding model with a different dimension requires deleting/rebuilding the DB (or indexing to a new `--data-dir`).
3. **Per-DB Auto-Linked KG State**: `HybridSearchEngine` keeps `graph_weight = 0.0` on unlinked DBs and automatically switches to `linked_graph_weight = 0.15` when `meta["kg_linker_backend"]` is present (`auto_enable_linked_graph = true`). Re-indexing all files via `doc_rag index --force` clears `link_fp:*` and `kg_linker_backend`, reverting the DB to `0.0` until `doc_rag link` is re-run.
4. **Class Naming Legacy**: `doc_rag.ocr.PaddleOCRService` (in `ocr/paddle_ocr.py`) handles **both** RapidOCR (default) and PaddleOCR. Keep exports in `ocr/__init__.py` backwards-compatible if refactoring.
5. **Gitignore Boundaries**: Never commit `doc_rag.toml`, `.temp/`, `.data/`, `.tools/`, `models/`, or `sample/`. Update `doc_rag.toml.example` and `cli.py:cmd_init()` together whenever adding new config fields to `config.py`.
6. **MCP v1/v2 Dual Support**: `mcp_server.py` checks `_IS_MCP_V2` because `mcp>=1.6.0` may resolve to 1.x (`FastMCP`) or 2.x (`MCPServer`), which pass `host`/`port` in different places (`__init__` vs `.run()`).
