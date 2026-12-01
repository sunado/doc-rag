# doc-rag

Cross-platform (**Windows & Linux**, **CPU-only or CUDA**) local-first CLI toolkit for **Knowledge Graph RAG** over a document folder.

## Features

- **Local-First Setup**: Everything stays inside this folder (`.venv/`, `.tools/uv/`, `.tools/llama.cpp/`, `models/`). Run setup once, then add `doc_rag` to your `PATH` manually to call it from anywhere.
- **Standard `llama.cpp` LLM Backend (Default Port `9992`)**: [scripts/start_llama_server.sh](scripts/start_llama_server.sh) (Linux) and [scripts/start_llama_server.ps1](scripts/start_llama_server.ps1) (Windows) automatically download `llama-server`, download **MiniCPM5 4-bit GGUF** (`openbmb/MiniCPM5-2B-GGUF` / `MiniCPM5-2B-Q4_K_M.gguf`), and start the server on port **`9992`** if it is not already running.
- **Fast CPU-First OCR via LLM Tool Calls (RapidOCR ONNX Runtime)**: Extracts embedded images (and scanned PDF pages) to `.temp/assets/` and has the LLM invoke `ocr_parse_image` (backed by **RapidOCR** running PP-OCRv6 ONNX models — fast setup & ~5–15× faster CPU inference with strong accuracy, or optional `paddleocr`) via OpenAI tool calls to parse images and tables into clean **GitHub-Flavored Markdown tables**.
- **Scoped Sibling `.temp/<folder>` and `.data/<folder>` Output Layout**: When you run `doc_rag index <target_folder>` (or `update`), `doc_rag` creates `.temp/<target_folder>/` and `.data/<target_folder>/` at the **same level** as `<target_folder>`, so indexing multiple folders under the same parent never conflicts:
  ```text
  parent_dir/
  ├── <target_folder>/             # Your doc, docx, pdf, xlsx, xls, ppt, pptx, txt, md files
  ├── .temp/
  │   └── <target_folder>/         # Converted Markdown + extracted image assets
  └── .data/
      └── <target_folder>/         # Indexed results
          ├── knowledge_graph.db   # SQLite + sqlite-vec Knowledge Graph & FTS5 DB
          ├── hashes.json          # SHA-256 hash manifest for incremental updates
          ├── README.md            # Simple usage guide for this data folder
          └── LICENSE              # MIT License
  ```
- **5 Core CLI Workflows**:
  1. `doc_rag index <folder>` — Discover files → convert to sibling `.temp/` Markdown → LLM calls PaddleOCR tool on images → extract KG & embed → write sibling `.data/`.
  2. `doc_rag update <folder>` — Check SHA-256 hashes → re-convert & re-index changed/added files, prune deleted files, and sync `.data/hashes.json`.
  3. `doc_rag search "<query>" --target <folder>` (alias `hybrid-search`) — Vector (`sqlite-vec`) + FTS5 BM25 + KG traversal (RRF) → synthesized answer + **file location** + **exact position in file**.
  4. `doc_rag serve-mcp --target <folder>` — Start MCP server (`stdio`, `streamable-http`, or `sse`).
  5. `doc_rag view [path]` — Launch **doc-rag Lens**, a local CBM-Lens-style web UI (`http://127.0.0.1:9749`) with interactive **Galaxy** & **Document Platforms** graph views, **Explore & File Content Reader** (jumping from any node/edge straight to exact file lines), **Architecture** diagnostics, and live **Search**.

---

## Local Setup

### Linux

```bash
# Install local uv, .venv dependencies, and fast RapidOCR (ONNX Runtime)
./scripts/setup_rag.sh cpu    # or: ./scripts/setup_rag.sh cuda
# Optional: set OCR_ENGINE=paddleocr ./scripts/setup_rag.sh cpu to use PaddleOCR instead

# Manually add doc_rag to your PATH (add this line to ~/.bashrc or ~/.zshrc)
export PATH="/path/to/doc_rag:/path/to/doc_rag/scripts:$PATH"
```

### Windows (PowerShell / CMD)

```powershell
uv venv
.\.venv\Scripts\Activate.ps1
uv pip install -e ".[ocr-cpu]"
```

Add `C:\path\to\doc_rag` (or `C:\path\to\doc_rag\scripts`) to your Windows User `PATH` so you can invoke `doc_rag` / `doc_rag.bat` from anywhere.

---

## Start `llama-server` (Default Port `9992`)

Automatically downloads `llama-server` (into `.tools/llama.cpp/`), downloads `MiniCPM5-2B-Q4_K_M.gguf` (into `models/`), and starts the server on `http://127.0.0.1:9992` if not already running:

**Linux:**
```bash
./scripts/start_llama_server.sh cpu              # CPU-only (-ngl 0)
./scripts/start_llama_server.sh vulkan           # Vulkan GPU — AMD / Intel / NVIDIA (-ngl 99)
./scripts/start_llama_server.sh cuda             # CUDA GPU (-ngl 99)
./scripts/start_llama_server.sh vulkan --background
```

**Windows (PowerShell):**
```powershell
.\scripts\start_llama_server.ps1 -Mode cpu
.\scripts\start_llama_server.ps1 -Mode vulkan
.\scripts\start_llama_server.ps1 -Mode cuda
```

---

## CLI Usage (`doc_rag` / `doc_rag.sh` / `doc_rag.bat`)

```bash
# Check environment (sqlite-vec, llama-server on port 9992, CUDA, PaddleOCR)
doc_rag doctor

# Estimate indexing time before running `index` (read-only; supports --device, --no-ocr, --no-llm-kg, --force, --json)
doc_rag check /path/to/my_docs

# Index a document folder (creates sibling .temp/ and .data/ next to my_docs)
doc_rag index /path/to/my_docs

# Incrementally update KG after modifying/adding/deleting files
doc_rag update /path/to/my_docs

# Hybrid search (returns Answer + File Location + Position in File)
doc_rag search "What was Q3 revenue?" --target /path/to/my_docs
doc_rag hybrid-search "What was Q3 revenue?" --data-dir /path/to/.data --json

# Show indexed files & KG stats
doc_rag status --target /path/to/my_docs

# Start MCP server (stdio default, or streamable-http)
doc_rag serve-mcp --target /path/to/my_docs
doc_rag serve-mcp --target /path/to/my_docs --transport streamable-http --port 8765

# Launch the interactive Knowledge Graph Lens web viewer (default http://127.0.0.1:9749)
doc_rag view                          # uses ./.data/knowledge_graph.db
doc_rag view /path/to/my_docs         # resolves sibling .data/knowledge_graph.db
doc_rag view /path/to/.data --port 9749 --no-open
```

### MCP Client Configuration Example (`stdio`)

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

## License

MIT — see [LICENSE](LICENSE).
