#!/usr/bin/env bash
set -euo pipefail

# Local-first setup script for doc-rag:
#   1. Ensures `uv` is available (installs locally into ./.tools/uv if missing)
#   2. Creates local ./.venv and installs doc-rag + dependencies (including fastembed)
#   3. Installs OCR engine (default: RapidOCR on ONNX Runtime — fast on CPU & tiny setup;
#      set OCR_ENGINE=paddleocr to install full PaddleOCR / PP-StructureV3 instead)
#   4. Pre-downloads local FastEmbed ONNX fallback embedding model into ./models/embeddings
#   5. Installs Stage-2 KG Linker (`kg-gliner` / GLiNER2.5) for `doc_rag link` & pre-downloads model
#   6. Sets executable permissions on helper scripts and creates default doc_rag.toml (ports 9992/9993)
#
# Usage:
#   ./scripts/setup_rag.sh [cpu|cuda]
#
# Optional env vars:
#   OCR_ENGINE=rapidocr        OCR engine: rapidocr (default, fast CPU ONNX) or paddleocr
#   SKIP_OCR=1                 Skip installing OCR packages
#   SKIP_OCR_DOWNLOAD=1        Skip warming up / pre-downloading OCR model weights
#   OCR_LANG=auto              Default OCR language (default: auto = multilingual EN+JA+ZH)
#   EMBEDDING_MODEL=...        Local FastEmbed ONNX fallback model (default: nomic-ai/nomic-embed-text-v1.5-Q)
#   SKIP_EMBED_DOWNLOAD=1      Skip pre-downloading local fallback embedding model weights
#   SKIP_KG_LINK=1             Skip installing Stage-2 KG linker (`gliner2`) for `doc_rag link`
#   LINK_MODEL=...             GLiNER2 model to pre-download (default: fastino/gliner2.5-multi-v1)
#   SKIP_LINK_DOWNLOAD=1       Skip pre-downloading GLiNER2 model weights
#   PADDLE_CUDA_INDEX_URL      Custom PaddlePaddle GPU wheel index URL when OCR_ENGINE=paddleocr in CUDA mode

SCRIPT_DIR="$(cd -P "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -P "$SCRIPT_DIR/.." && pwd)"

MODE="${1:-cpu}"
if [[ "$MODE" != "cpu" && "$MODE" != "cuda" ]]; then
  echo "Usage: $0 [cpu|cuda]" >&2
  exit 1
fi

OCR_ENGINE="${OCR_ENGINE:-rapidocr}"
SKIP_OCR="${SKIP_OCR:-0}"
SKIP_OCR_DOWNLOAD="${SKIP_OCR_DOWNLOAD:-0}"
OCR_LANG="${OCR_LANG:-auto}"
EMBEDDING_MODEL="${EMBEDDING_MODEL:-microsoft/harrier-oss-v1-270m}"
SKIP_EMBED_DOWNLOAD="${SKIP_EMBED_DOWNLOAD:-0}"
SKIP_KG_LINK="${SKIP_KG_LINK:-0}"
LINK_MODEL="${LINK_MODEL:-fastino/gliner2.5-multi-v1}"
SKIP_LINK_DOWNLOAD="${SKIP_LINK_DOWNLOAD:-0}"
TORCH_CPU_INDEX_URL="${TORCH_CPU_INDEX_URL:-https://download.pytorch.org/whl/cpu}"
TOOLS_DIR="$PROJECT_ROOT/.tools"
LOCAL_UV_DIR="$TOOLS_DIR/uv"
VENV_DIR="$PROJECT_ROOT/.venv"

# Honor OS custom Root CA certificates (e.g. Debian /usr/local/share/ca-certificates -> /etc/ssl/certs/ca-certificates.crt)
export UV_NATIVE_TLS="${UV_NATIVE_TLS:-true}"
for ca_bundle in /etc/ssl/certs/ca-certificates.crt /etc/pki/tls/certs/ca-bundle.crt /etc/ssl/cert.pem; do
  if [ -f "$ca_bundle" ]; then
    export SSL_CERT_FILE="${SSL_CERT_FILE:-$ca_bundle}"
    export REQUESTS_CA_BUNDLE="${REQUESTS_CA_BUNDLE:-$ca_bundle}"
    export CURL_CA_BUNDLE="${CURL_CA_BUNDLE:-$ca_bundle}"
    break
  fi
done

mkdir -p "$TOOLS_DIR" "$PROJECT_ROOT/models"

# 1. Ensure uv is installed (prefer existing uv, otherwise install locally under ./.tools/uv)
if [ -x "$LOCAL_UV_DIR/uv" ]; then
  UV_BIN="$LOCAL_UV_DIR/uv"
elif command -v uv >/dev/null 2>&1; then
  UV_BIN="$(command -v uv)"
else
  echo "[setup_rag] Installing uv locally into $LOCAL_UV_DIR ..."
  mkdir -p "$LOCAL_UV_DIR"
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$LOCAL_UV_DIR" INSTALLER_NO_MODIFY_PATH=1 sh
  UV_BIN="$LOCAL_UV_DIR/uv"
fi
echo "[setup_rag] Using uv: $UV_BIN"

# 2. Create local virtual environment and install doc-rag + core libraries
cd "$PROJECT_ROOT"
if [ ! -d "$VENV_DIR" ]; then
  echo "[setup_rag] Creating local virtual environment at $VENV_DIR ..."
  "$UV_BIN" venv "$VENV_DIR"
fi

echo "[setup_rag] Installing doc-rag core packages into .venv ..."
"$UV_BIN" pip install --python "$VENV_DIR/bin/python" -e ".[dev]"

# 3. Install OCR engine (default: fast RapidOCR on ONNX Runtime; opt-in: OCR_ENGINE=paddleocr)
if [ "$SKIP_OCR" != "1" ]; then
  if [ "$OCR_ENGINE" = "paddleocr" ]; then
    if [ "$MODE" = "cuda" ]; then
      echo "[setup_rag] Installing PaddleOCR (CUDA mode)..."
      if [ -n "${PADDLE_CUDA_INDEX_URL:-}" ]; then
        "$UV_BIN" pip install --python "$VENV_DIR/bin/python" paddlepaddle-gpu --extra-index-url "$PADDLE_CUDA_INDEX_URL"
      else
        "$UV_BIN" pip install --python "$VENV_DIR/bin/python" paddlepaddle-gpu \
          --extra-index-url https://www.paddlepaddle.org.cn/packages/stable/cu126/ || {
            echo "[setup_rag] Warning: paddlepaddle-gpu wheel failed for default CUDA index; installing CPU paddlepaddle fallback." >&2
            "$UV_BIN" pip install --python "$VENV_DIR/bin/python" paddlepaddle
          }
      fi
      "$UV_BIN" pip install --python "$VENV_DIR/bin/python" paddleocr
    else
      echo "[setup_rag] Installing PaddleOCR (CPU mode)..."
      "$UV_BIN" pip install --python "$VENV_DIR/bin/python" -e ".[ocr-paddle-cpu]"
    fi

    if [ "$SKIP_OCR_DOWNLOAD" != "1" ]; then
      echo "[setup_rag] Downloading PaddleOCR models (device=$MODE, lang=$OCR_LANG)..."
      PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT=0 \
      FLAGS_use_mkldnn=0 \
      "$VENV_DIR/bin/python" - "$MODE" "$OCR_LANG" <<'PYEOF'
import os, sys, tempfile
from pathlib import Path

mode = sys.argv[1]
lang = sys.argv[2]
device = "gpu" if mode == "cuda" else "cpu"

if mode != "cuda":
    os.environ.setdefault("PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT", "0")
    os.environ.setdefault("FLAGS_use_mkldnn", "0")

from PIL import Image, ImageDraw
import paddleocr

with tempfile.TemporaryDirectory() as tmp:
    img_path = Path(tmp) / "warmup.png"
    img = Image.new("RGB", (320, 120), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((20, 40), "doc-rag OCR warmup", fill=(0, 0, 0))
    img.save(img_path)

    if hasattr(paddleocr, "PPStructureV3"):
        print("[setup_rag] Initializing PPStructureV3 to download layout & table models...")
        try:
            v3_kwargs = dict(
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
                use_table_recognition=True,
                device=device,
            )
            if mode != "cuda":
                v3_kwargs["enable_mkldnn"] = False
            try:
                pipe = paddleocr.PPStructureV3(**v3_kwargs)
            except TypeError:
                v3_kwargs.pop("enable_mkldnn", None)
                pipe = paddleocr.PPStructureV3(**v3_kwargs)
            list(pipe.predict(input=str(img_path)))
            print("[setup_rag] PPStructureV3 models downloaded successfully.")
            sys.exit(0)
        except Exception as exc:
            print(f"[setup_rag] PPStructureV3 warmup warning ({exc}); warming up standard PaddleOCR...")

    try:
        ocr_kwargs = dict(lang=lang, device=device)
        if mode != "cuda":
            ocr_kwargs["enable_mkldnn"] = False
        ocr = paddleocr.PaddleOCR(**ocr_kwargs)
        if hasattr(ocr, "predict"):
            list(ocr.predict(str(img_path)))
        else:
            ocr.ocr(str(img_path))
    except TypeError:
        ocr = paddleocr.PaddleOCR(
            use_angle_cls=True,
            lang=lang,
            use_gpu=(mode == "cuda"),
            enable_mkldnn=False,
            show_log=False,
        )
        ocr.ocr(str(img_path), cls=True)
    print("[setup_rag] PaddleOCR models downloaded successfully.")
PYEOF
    fi
  else
    if [ "$MODE" = "cuda" ]; then
      echo "[setup_rag] Installing RapidOCR (CUDA ONNX Runtime mode)..."
      "$UV_BIN" pip install --python "$VENV_DIR/bin/python" -e ".[ocr-cuda]" || {
        echo "[setup_rag] Warning: onnxruntime-gpu install failed; falling back to CPU onnxruntime." >&2
        "$UV_BIN" pip install --python "$VENV_DIR/bin/python" -e ".[ocr-cpu]"
      }
    else
      echo "[setup_rag] Installing RapidOCR (fast CPU ONNX Runtime mode)..."
      "$UV_BIN" pip install --python "$VENV_DIR/bin/python" -e ".[ocr-cpu]"
    fi

    if [ "$SKIP_OCR_DOWNLOAD" != "1" ]; then
      echo "[setup_rag] Warming up RapidOCR ONNX models (device=$MODE, lang=$OCR_LANG)..."
      "$VENV_DIR/bin/python" - "$MODE" "$OCR_LANG" <<'PYEOF'
import sys, tempfile
from pathlib import Path
from PIL import Image, ImageDraw
from doc_rag.config import OCRConfig
from doc_rag.ocr import PaddleOCRService

mode = sys.argv[1]
lang = sys.argv[2]
svc = PaddleOCRService(OCRConfig(engine="rapidocr", device=mode, lang=lang))
with tempfile.TemporaryDirectory() as tmp:
    img_path = Path(tmp) / "warmup.png"
    img = Image.new("RGB", (320, 120), color=(255, 255, 255))
    ImageDraw.Draw(img).text((20, 40), "doc-rag RapidOCR warmup", fill=(0, 0, 0))
    img.save(img_path)
    res = svc.parse_image_to_markdown(img_path)
    print(f"[setup_rag] RapidOCR ready (engine={res['engine']}).")
PYEOF
    fi
  fi
fi

# 4. Pre-download local FastEmbed ONNX embedding model into ./models/embeddings
if [ "$SKIP_EMBED_DOWNLOAD" != "1" ]; then
  EMBED_CACHE_DIR="$PROJECT_ROOT/models/embeddings"
  mkdir -p "$EMBED_CACHE_DIR"
  echo "[setup_rag] Pre-downloading local embedding model ($EMBEDDING_MODEL) into $EMBED_CACHE_DIR ..."
  "$VENV_DIR/bin/python" - "$EMBEDDING_MODEL" "$EMBED_CACHE_DIR" <<'PYEOF'
import sys
from doc_rag.config import EmbeddingConfig
from doc_rag.llm.client import EmbeddingClient

model_name = sys.argv[1]
cache_dir = sys.argv[2]

cfg = EmbeddingConfig(
    provider="sentence-transformers",
    sentence_transformers_model=model_name,
    dimension=640,
    cache_dir=cache_dir,
    fallback_to_fastembed=False,
    fallback_to_hash=False,
)
with EmbeddingClient(cfg) as client:
    cfg.dimension = client.resolve_dimension()
    vec = client.embed_query("doc-rag local embedding warmup")
    print(f"[setup_rag] Embedding model ready: {client.active_model} (provider={client.active_provider}, dim={len(vec)}).")
PYEOF
fi

# 5. Install Stage-2 KG Linker (`kg-gliner` / GLiNER2.5) for `doc_rag link`
if [ "$SKIP_KG_LINK" != "1" ]; then
  if [ "$MODE" = "cpu" ]; then
    echo "[setup_rag] Installing Stage-2 KG linker (GLiNER2, CPU PyTorch mode)..."
    "$UV_BIN" pip install --python "$VENV_DIR/bin/python" torch --index-url "$TORCH_CPU_INDEX_URL" || \
      echo "[setup_rag] Warning: CPU torch index failed; falling back to default PyPI torch." >&2
    "$UV_BIN" pip install --python "$VENV_DIR/bin/python" -e ".[kg-gliner]"
  else
    echo "[setup_rag] Installing Stage-2 KG linker (GLiNER2, CUDA mode)..."
    "$UV_BIN" pip install --python "$VENV_DIR/bin/python" -e ".[kg-gliner]"
  fi

  if [ "$SKIP_LINK_DOWNLOAD" != "1" ]; then
    echo "[setup_rag] Pre-downloading GLiNER2 model ($LINK_MODEL)..."
    "$VENV_DIR/bin/python" - "$LINK_MODEL" <<'PYEOF'
import sys
from gliner2 import AutoExtractor

model_name = sys.argv[1]
AutoExtractor.from_pretrained(model_name)
print(f"[setup_rag] GLiNER2 linker model ready: {model_name}.")
PYEOF
  fi
fi

# 6. Make scripts executable and initialize local default doc_rag.toml (ports 9992/9993) if absent
chmod +x "$SCRIPT_DIR/start_llama_server.sh" "$SCRIPT_DIR/setup_rag.sh" "$SCRIPT_DIR/doc_rag.sh"
if [ -f "$PROJECT_ROOT/doc_rag" ]; then
  chmod +x "$PROJECT_ROOT/doc_rag"
fi

if [ ! -f "$PROJECT_ROOT/doc_rag.toml" ]; then
  "$VENV_DIR/bin/doc-rag" init --device "$MODE" --output "$PROJECT_ROOT/doc_rag.toml"
fi

echo ""
echo "============================================================"
echo " doc-rag local setup complete (mode: $MODE)"
echo "============================================================"
echo "Add doc_rag to your PATH manually:"
echo "  export PATH=\"$PROJECT_ROOT:$PROJECT_ROOT/scripts:\$PATH\""
echo ""
echo "Next steps:"
echo "  1. Start llama.cpp chat LLM server (MiniCPM5 LLM on :9992; embeddings run locally via sentence-transformers):"
echo "       $SCRIPT_DIR/start_llama_server.sh $MODE"
echo "  2. Run doc_rag from anywhere:"
echo "       doc_rag doctor"
echo "       doc_rag index /path/to/your_docs"
echo "       doc_rag link /path/to/your_docs"
echo "       doc_rag search \"Your question\" --target /path/to/your_docs"
echo "       doc_rag serve-mcp --target /path/to/your_docs"
echo "============================================================"
