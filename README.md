# doc-rag

Local-first, cross-platform (**Linux & Windows**, **CPU / CUDA / Vulkan**) CLI toolkit for **Knowledge Graph RAG** over local document folders.

## Use Case

`doc-rag` turns a local folder of mixed office and text documents (`.pdf`, `.docx`, `.doc`, `.xlsx`, `.xls`, `.pptx`, `.ppt`, `.md`, `.txt`) into a private, queryable **Knowledge Graph + Hybrid Search** index without sending data to external APIs.

- **Document Q&A with Exact Citations**: Combines multilingual dense vector search (`sqlite-vec` with `harrier-oss-v1-270m`), lexical BM25 (`FTS5` with EN/JA tokenization), and Knowledge Graph traversal (RRF) to return synthesized answers with exact **file location** and **position in file** (page/sheet, section, line range, character offsets).
- **Two-Stage Knowledge Graph Pipeline**: Fast ingestion via `doc_rag index` (local multilingual heuristic KG, `chunk_size = 2000` with table-header repetition), followed by optional high-precision semantic linking via `doc_rag link` (**GLiNER2.5** multilingual encoder). KG retrieval auto-enables per database (`linked_graph_weight = 0.15`) only after `link` has run — unlinked folders stay pure Vector + FTS5 (`0.0`).
- **Scanned Docs & Embedded Tables**: Automatically extracts images / scanned PDF pages and parses them into clean GitHub-Flavored Markdown tables via local OCR (**RapidOCR** ONNX Runtime by default, optional **PaddleOCR**) orchestrated through LLM tool calls.
- **Incremental Sync**: Tracks SHA-256 hashes so re-running `update` only re-indexes new or modified files and prunes deleted ones.
- **AI Assistant Integration (MCP)**: Exposes hybrid search, KG traversal, and chunk lookup to MCP clients (`stdio`, `streamable-http`, `sse`).
- **Interactive Graph Explorer**: Includes **doc-rag Lens**, a local web UI (`http://127.0.0.1:9749`) for visualizing entity/document graphs and jumping straight to source file content.

> For codebase architecture, internal modules, configuration reference, and current development status, see [Agents.md](Agents.md).

---

## Setup Guide

Everything installs locally inside the repository (`.venv/`, `.tools/`, `models/`).

### 1. Install Dependencies

**Linux:**
```bash
# Installs local uv, creates .venv, installs doc-rag + RapidOCR + FastEmbed + GLiNER2.5 (`doc_rag link`), and generates doc_rag.toml
./scripts/setup_rag.sh cpu     # or: ./scripts/setup_rag.sh cuda

# Optional: skip GLiNER2.5 Stage-2 KG linker install (`SKIP_KG_LINK=1`) or use PaddleOCR (`OCR_ENGINE=paddleocr`)
# SKIP_KG_LINK=1 ./scripts/setup_rag.sh cpu

# Add doc_rag to your PATH (persist in ~/.bashrc or ~/.zshrc)
export PATH="/path/to/doc_rag:/path/to/doc_rag/scripts:$PATH"
```

**Windows (PowerShell):**
```powershell
uv venv
.\.venv\Scripts\Activate.ps1
uv pip install -e ".[ocr-cpu]"   # or ".[ocr-cuda]", plus ".[kg-gliner]" for Stage-2 KG linking
doc-rag init --device cpu        # or --device cuda
```
Add `C:\path\to\doc_rag` (or `C:\path\to\doc_rag\scripts`) to your Windows User `PATH` to invoke `doc_rag` / `doc_rag.bat` from anywhere.

**(Optional) For Intel CPU**  
Install openvino for speedup ONNX Runtime

```bash
.tools/uv/uv pip install --python .venv/bin/python openvino 
``` 

### 2. (Optional) Start Local LLM & Embedding Servers (`llama-server`)

If the machine have GPU or AVX512 CPU, You should start llama-cpp for speedup and more accuracy index.  

The launcher automatically downloads prebuilt `llama-server` (into `.tools/llama.cpp/`), **LFM2.5-1.2B** GGUF, and **harrier-oss-v1-270M** GGUF (94+ languages incl. EN & JA, 640d, 32K trained context, into `models/`), then starts both the chat LLM (`http://127.0.0.1:9992`, `--reasoning off`) and the dedicated embedding server (`http://127.0.0.1:9993`, `--embedding --pooling last`) if not already running:

**Linux:**
```bash
./scripts/start_llama_server.sh cpu                  # CPU-only
./scripts/start_llama_server.sh vulkan               # AMD / Intel GPU via Vulkan
./scripts/start_llama_server.sh cuda                 # NVIDIA GPU via CUDA
./scripts/start_llama_server.sh vulkan --background  # Run in background
```

**Windows (PowerShell):**
```powershell
.\scripts\start_llama_server.ps1 -Mode cpu
.\scripts\start_llama_server.ps1 -Mode vulkan
.\scripts\start_llama_server.ps1 -Mode cuda
```

### 3. Verify Environment

```bash
doc_rag doctor
```

---

## Main Usage Commands

When indexing or updating `<target_folder>`, `doc_rag` writes scoped sibling folders `.temp/<target_folder>/` (converted Markdown & images) and `.data/<target_folder>/` (`knowledge_graph.db`, `hashes.json`) next to `<target_folder>`.

```bash
# 1. Estimate indexing time before running (read-only)
doc_rag check /path/to/my_docs

# 2. Index a document folder (fast heuristic KG by default; pass --llm-kg to extract KG with LLM, or --no-ocr)
doc_rag index /path/to/my_docs

# 3. Optional Stage-2 semantic KG linking with GLiNER2.5 (rebuilds clean entities & relations without re-converting/re-embedding;
#    automatically enables KG retrieval `linked_graph_weight = 0.15` for this folder's DB)
doc_rag link /path/to/my_docs

# 4. Incrementally update after adding, editing, or deleting files
doc_rag update /path/to/my_docs

# 5. Hybrid search (Answer + File Location + Position in File)
doc_rag search "What was Q3 revenue?" --target /path/to/my_docs
doc_rag search "What was Q3 revenue?" --target /path/to/my_docs --no-llm --json

# 6. Inspect indexed documents and Knowledge Graph stats
doc_rag status --target /path/to/my_docs

# 7. Launch the interactive Knowledge Graph web viewer (http://127.0.0.1:9749)
doc_rag view /path/to/my_docs

# 8. Start the MCP server for AI clients
doc_rag serve-mcp --target /path/to/my_docs
doc_rag serve-mcp --target /path/to/my_docs --transport streamable-http --port 8765
```

### MCP Client Configuration (`stdio`)

```json
{
  "mcpServers": {
    "doc-rag": {
      "command": "doc_rag",
      "args": ["serve-mcp", "--target", "/path/to/my_docs"]
    }
  }
}
```

MCP tools return **compact, token-lean results by default** (minified JSON, deduplicated `files` map, short positions). Pass `compact: false` on a tool call, or set `[mcp] compact = false` / `DOC_RAG_MCP_COMPACT=false`, for verbose payloads.

Configuration defaults can be customized via `doc_rag.toml` (see [doc_rag.toml.example](doc_rag.toml.example)) or `DOC_RAG_*` environment variables.

## License

MIT — see [LICENSE](LICENSE).
