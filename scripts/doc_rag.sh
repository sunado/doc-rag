#!/usr/bin/env bash
set -euo pipefail

# Execute doc-rag CLI using this project's local .venv and local .tools.
# Preserves the caller's current working directory so it can be called from anywhere once on PATH.

SCRIPT_PATH="${BASH_SOURCE[0]}"
while [ -L "$SCRIPT_PATH" ]; do
  SCRIPT_DIR="$(cd -P "$(dirname "$SCRIPT_PATH")" && pwd)"
  SCRIPT_PATH="$(readlink "$SCRIPT_PATH")"
  [[ "$SCRIPT_PATH" != /* ]] && SCRIPT_PATH="$SCRIPT_DIR/$SCRIPT_PATH"
done
SCRIPT_DIR="$(cd -P "$(dirname "$SCRIPT_PATH")" && pwd)"
PROJECT_ROOT="$(cd -P "$SCRIPT_DIR/.." && pwd)"

VENV_BIN="$PROJECT_ROOT/.venv/bin"
LOCAL_LLAMA_DIR="$PROJECT_ROOT/.tools/llama.cpp"

# Avoid PaddlePaddle 3.3.x PIR/oneDNN CPU crash on Linux/Debian 13
export PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT="${PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT:-0}"
export FLAGS_use_mkldnn="${FLAGS_use_mkldnn:-0}"

# Honor system Root CA certificates behind corporate proxies
for ca_bundle in /etc/ssl/certs/ca-certificates.crt /etc/pki/tls/certs/ca-bundle.crt /etc/ssl/cert.pem; do
  if [ -f "$ca_bundle" ]; then
    export SSL_CERT_FILE="${SSL_CERT_FILE:-$ca_bundle}"
    export REQUESTS_CA_BUNDLE="${REQUESTS_CA_BUNDLE:-$ca_bundle}"
    break
  fi
done

if [ -d "$LOCAL_LLAMA_DIR" ]; then
  LLAMA_FOUND="$(find "$LOCAL_LLAMA_DIR" -maxdepth 4 -type f -name 'llama-server' 2>/dev/null | head -n 1 || true)"
  if [ -n "$LLAMA_FOUND" ]; then
    LLAMA_BIN_DIR="$(dirname "$LLAMA_FOUND")"
    export PATH="${LLAMA_BIN_DIR}:${PATH}"
    export LD_LIBRARY_PATH="${LLAMA_BIN_DIR}:${LD_LIBRARY_PATH:-}"
  fi
fi

if [ -x "$VENV_BIN/doc-rag" ]; then
  exec "$VENV_BIN/doc-rag" "$@"
elif [ -x "$VENV_BIN/python" ]; then
  exec "$VENV_BIN/python" -m doc_rag "$@"
else
  echo "Error: Local virtual environment not found at $PROJECT_ROOT/.venv" >&2
  echo "Run setup first: $PROJECT_ROOT/scripts/setup_rag.sh" >&2
  exit 1
fi
