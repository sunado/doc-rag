#!/usr/bin/env bash
set -euo pipefail

# Local-first llama.cpp server launcher for doc-rag:
#   1. Checks if llama-server is already running on HOST:PORT (default 127.0.0.1:9992)
#   2. Auto-downloads prebuilt llama-server into ./.tools/llama.cpp if not installed
#   3. Auto-downloads MiniCPM5 4-bit GGUF into ./models if not present
#   4. Starts llama-server (foreground by default, or background with --background / BACKGROUND=1)
#
# Usage:
#   ./scripts/start_llama_server.sh [cpu|cuda|vulkan] [--background]
#
# Environment overrides:
#   HOST=127.0.0.1  PORT=9992  CTX_SIZE=16384(gpu)/8192(cpu)  NGL=99(gpu)/0(cpu)
#   PARALLEL=4(gpu)/1(cpu)  FLASH_ATTN=on  CACHE_TYPE_K=q8_0(gpu)/q4_0(cpu)  CACHE_TYPE_V=q8_0(gpu)/q4_0(cpu)
#   CUDA_VERSION=13
#   MODEL_REPO=openbmb/MiniCPM5-2B-GGUF  MODEL_FILE=MiniCPM5-2B-Q4_K_M.gguf
#   LLAMA_DIR=./.tools/llama.cpp  MODEL_DIR=./models  BACKGROUND=0

SCRIPT_PATH="${BASH_SOURCE[0]}"
while [ -L "$SCRIPT_PATH" ]; do
  SCRIPT_DIR="$(cd -P "$(dirname "$SCRIPT_PATH")" && pwd)"
  SCRIPT_PATH="$(readlink "$SCRIPT_PATH")"
  [[ "$SCRIPT_PATH" != /* ]] && SCRIPT_PATH="$SCRIPT_DIR/$SCRIPT_PATH"
done
SCRIPT_DIR="$(cd -P "$(dirname "$SCRIPT_PATH")" && pwd)"
PROJECT_ROOT="$(cd -P "$SCRIPT_DIR/.." && pwd)"

MODE="cpu"
BACKGROUND="${BACKGROUND:-0}"
for arg in "$@"; do
  case "$arg" in
    cpu|cuda|vulkan)
      MODE="$arg"
      ;;
    --background|-d)
      BACKGROUND=1
      ;;
    -h|--help)
      echo "Usage: $0 [cpu|cuda|vulkan] [--background]"
      echo "Defaults: MODE=cpu, HOST=127.0.0.1, PORT=9992"
      exit 0
      ;;
    *)
      echo "Unknown argument: $arg" >&2
      echo "Usage: $0 [cpu|cuda|vulkan] [--background]" >&2
      exit 1
      ;;
  esac
done

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-9992}"
if [ "$MODE" = "cuda" ] || [ "$MODE" = "vulkan" ]; then
  PARALLEL="${PARALLEL:-4}"
  CTX_SIZE="${CTX_SIZE:-16384}"
  CACHE_TYPE_K="${CACHE_TYPE_K:-q8_0}"
  CACHE_TYPE_V="${CACHE_TYPE_V:-q8_0}"
else
  PARALLEL="${PARALLEL:-1}"
  CTX_SIZE="${CTX_SIZE:-8192}"
  CACHE_TYPE_K="${CACHE_TYPE_K:-q4_0}"
  CACHE_TYPE_V="${CACHE_TYPE_V:-q4_0}"
fi
FLASH_ATTN="${FLASH_ATTN:-on}"
CUDA_VERSION="${CUDA_VERSION:-13}"
MODEL_DIR="${MODEL_DIR:-$PROJECT_ROOT/models}"
MODEL_REPO="${MODEL_REPO:-openbmb/MiniCPM5-2B-GGUF}"
MODEL_FILE="${MODEL_FILE:-MiniCPM5-2B-Q4_K_M.gguf}"
LLAMA_DIR="${LLAMA_DIR:-$PROJECT_ROOT/.tools/llama.cpp}"
LOG_FILE="${LOG_FILE:-$PROJECT_ROOT/.tools/llama-server.log}"
PID_FILE="${PID_FILE:-$PROJECT_ROOT/.tools/llama-server.pid}"

# Ensure system Root CA bundle (e.g. Debian /usr/local/share/ca-certificates -> /etc/ssl/certs/ca-certificates.crt)
# is honored by Python, huggingface_hub, and curl behind corporate proxies.
for ca_bundle in /etc/ssl/certs/ca-certificates.crt /etc/pki/tls/certs/ca-bundle.crt /etc/ssl/cert.pem; do
  if [ -f "$ca_bundle" ]; then
    export SSL_CERT_FILE="${SSL_CERT_FILE:-$ca_bundle}"
    export REQUESTS_CA_BUNDLE="${REQUESTS_CA_BUNDLE:-$ca_bundle}"
    export CURL_CA_BUNDLE="${CURL_CA_BUNDLE:-$ca_bundle}"
    break
  fi
done

is_server_running() {
  if command -v curl >/dev/null 2>&1; then
    curl -fsS --max-time 2 "http://${HOST}:${PORT}/health" >/dev/null 2>&1 && return 0
    curl -fsS --max-time 2 "http://${HOST}:${PORT}/v1/models" >/dev/null 2>&1 && return 0
  fi
  if command -v python3 >/dev/null 2>&1; then
    python3 -c "import socket, sys; s = socket.socket(); s.settimeout(1.0); sys.exit(0 if s.connect_ex(('${HOST}', int('${PORT}'))) == 0 else 1)" >/dev/null 2>&1 && return 0
  fi
  return 1
}

binary_matches_mode() {
  local bin_path="$1"
  local bin_dir
  bin_dir="$(dirname "$bin_path")"
  case "$MODE" in
    vulkan)
      compgen -G "$bin_dir/libggml-vulkan.so*" >/dev/null 2>&1 && return 0
      return 1
      ;;
    cuda)
      if ! compgen -G "$bin_dir/libggml-cuda.so*" >/dev/null 2>&1; then
        return 1
      fi
      local cuda_so
      cuda_so="$(compgen -G "$bin_dir/libggml-cuda.so*" | head -n 1 || true)"
      if [ -n "$cuda_so" ] && command -v ldd >/dev/null 2>&1; then
        local ldd_out
        ldd_out="$(ldd "$cuda_so" 2>/dev/null || true)"
        if echo "$ldd_out" | grep -qE "(libcudart|libcublas)\.so\."; then
          echo "$ldd_out" | grep -qE "(libcudart|libcublas)\.so\.${CUDA_VERSION}(\b|$)" && return 0
          return 1
        fi
      fi
      if [ -f "$(dirname "$bin_dir")/.cuda-version" ]; then
        [ "$(cat "$(dirname "$bin_dir")/.cuda-version")" = "$CUDA_VERSION" ] && return 0
        return 1
      fi
      return 0
      ;;
    *)
      return 0
      ;;
  esac
}

find_llama_server() {
  local mode_dir="$LLAMA_DIR/$MODE"
  if [ -x "$mode_dir/llama-server" ] && binary_matches_mode "$mode_dir/llama-server"; then
    echo "$mode_dir/llama-server"
    return 0
  fi
  if [ -d "$mode_dir" ]; then
    local found_mode
    found_mode="$(find "$mode_dir" -maxdepth 3 -type f -name 'llama-server' 2>/dev/null | head -n 1 || true)"
    if [ -n "$found_mode" ]; then
      chmod +x "$found_mode"
      if binary_matches_mode "$found_mode"; then
        echo "$found_mode"
        return 0
      fi
    fi
  fi
  if [ -x "$LLAMA_DIR/llama-server" ] && binary_matches_mode "$LLAMA_DIR/llama-server"; then
    echo "$LLAMA_DIR/llama-server"
    return 0
  fi
  if [ -d "$LLAMA_DIR" ]; then
    local candidate
    while IFS= read -r candidate; do
      [ -z "$candidate" ] && continue
      chmod +x "$candidate"
      if binary_matches_mode "$candidate"; then
        echo "$candidate"
        return 0
      fi
    done < <(find "$LLAMA_DIR" -maxdepth 4 -type f -name 'llama-server' 2>/dev/null || true)
  fi
  if command -v llama-server >/dev/null 2>&1; then
    local sys_bin
    sys_bin="$(command -v llama-server)"
    if [ "$MODE" = "cpu" ] || binary_matches_mode "$sys_bin"; then
      echo "$sys_bin"
      return 0
    fi
  fi
  return 1
}

download_llama_server() {
  local target_dir="$LLAMA_DIR/$MODE"
  mkdir -p "$target_dir"
  echo "[start_llama_server] llama-server (${MODE}) not found. Downloading latest llama.cpp release (${MODE}) into $target_dir ..."

  local py_bin
  if [ -x "$PROJECT_ROOT/.venv/bin/python" ]; then
    py_bin="$PROJECT_ROOT/.venv/bin/python"
  elif command -v python3 >/dev/null 2>&1; then
    py_bin="$(command -v python3)"
  else
    echo "Error: python3 is required to resolve the latest llama.cpp release asset." >&2
    exit 1
  fi

  local release_json_file asset_lines
  release_json_file="$(mktemp)"
  trap 'rm -f "$release_json_file"' RETURN

  curl -fsSL \
    -H "User-Agent: doc-rag-installer" \
    -H "Accept: application/vnd.github+json" \
    -o "$release_json_file" \
    "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10"

  asset_lines="$("$py_bin" - "$MODE" "$release_json_file" "$CUDA_VERSION" <<'PYEOF'
import json, platform, re, sys

mode = sys.argv[1].lower()
release_path = sys.argv[2]
cuda_ver = sys.argv[3].strip()
machine = platform.machine().lower()
arch = "arm64" if machine in ("aarch64", "arm64") else "x64"

with open(release_path, "r", encoding="utf-8") as f:
    releases = json.load(f)
if isinstance(releases, dict):
    releases = [releases]

accel_tags = ("cuda", "vulkan", "rocm", "sycl", "opencl", "kompute", "openvino", "zdnn")

def cuda_version_tuple(name):
    m = re.search(r"cuda-(\d+)(?:\.(\d+))?", name.lower())
    if not m:
        return (0, 0)
    return (int(m.group(1)), int(m.group(2) or 0))

def pick_from_release(assets):
    ubuntu_bins = [
        a for a in assets
        if a["name"].lower().startswith("llama-")
        and "bin-ubuntu-" in a["name"].lower()
        and f"-{arch}." in a["name"].lower()
        and (a["name"].endswith(".tar.gz") or a["name"].endswith(".zip"))
    ]
    if mode == "cuda":
        cuda_bins = [a for a in ubuntu_bins if "-cuda-" in a["name"].lower()]
        if not cuda_bins:
            return []
        # Prefer configured CUDA major version (default CUDA 13.x), newest minor first
        preferred_tag = f"cuda-{cuda_ver}"
        cuda_bins.sort(
            key=lambda a: (
                0 if preferred_tag in a["name"].lower() else 1,
                tuple(-x for x in cuda_version_tuple(a["name"])),
                a["name"],
            )
        )
        chosen = cuda_bins[0]
        # Also locate matching cudart runtime archive if available
        suffix = chosen["name"].split("bin-ubuntu-", 1)[1]
        cudart = next(
            (a for a in assets if a["name"].lower().startswith("cudart-") and a["name"].endswith(suffix)),
            None,
        )
        return [chosen] + ([cudart] if cudart else [])
    if mode == "vulkan":
        vulkan_bins = [a for a in ubuntu_bins if "-vulkan-" in a["name"].lower()]
        return [vulkan_bins[0]] if vulkan_bins else []
    cpu_bins = [
        a for a in ubuntu_bins
        if not any(tag in a["name"].lower() for tag in accel_tags)
    ]
    if cpu_bins:
        return [cpu_bins[0]]
    return [ubuntu_bins[0]] if ubuntu_bins else []

chosen_list = []
for rel in releases:
    chosen_list = pick_from_release(rel.get("assets", []))
    if chosen_list:
        break

if not chosen_list:
    sys.stderr.write(f"Could not find a Linux {arch} ({mode}) llama.cpp release asset.\n")
    sys.exit(1)

for item in chosen_list:
    print(item["name"] + "\t" + item["browser_download_url"])
PYEOF
)"
  rm -f "$release_json_file"
  trap - RETURN

  if [ "$MODE" = "cuda" ]; then
    rm -rf "$target_dir"/llama-* "$target_dir"/cudart-*
  fi

  while IFS=$'\t' read -r asset_name asset_url; do
    [ -z "$asset_name" ] && continue
    local archive_path="$target_dir/$asset_name"
    echo "[start_llama_server] Downloading $asset_name ..."
    curl -fL --retry 3 -o "${archive_path}.part" "$asset_url"
    mv "${archive_path}.part" "$archive_path"

    echo "[start_llama_server] Extracting $asset_name ..."
    if [[ "$asset_name" == *.tar.gz ]]; then
      tar -xzf "$archive_path" -C "$target_dir"
    elif [[ "$asset_name" == *.zip ]]; then
      if command -v unzip >/dev/null 2>&1; then
        unzip -o -q "$archive_path" -d "$target_dir"
      else
        "$py_bin" -m zipfile -e "$archive_path" "$target_dir"
      fi
    fi
    rm -f "$archive_path"
  done <<< "$asset_lines"

  if [ "$MODE" = "cuda" ]; then
    printf '%s\n' "$CUDA_VERSION" >"$target_dir/.cuda-version"
  fi
}

download_gguf_model() {
  mkdir -p "$MODEL_DIR"
  local model_path="$MODEL_DIR/$MODEL_FILE"
  if [ -f "$model_path" ]; then
    return 0
  fi

  echo "[start_llama_server] Model not found at $model_path"
  if command -v hf >/dev/null 2>&1; then
    echo "[start_llama_server] Downloading $MODEL_REPO/$MODEL_FILE via hf..."
    hf download "$MODEL_REPO" "$MODEL_FILE" --local-dir "$MODEL_DIR"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    echo "[start_llama_server] Downloading $MODEL_REPO/$MODEL_FILE via huggingface-cli..."
    huggingface-cli download "$MODEL_REPO" "$MODEL_FILE" --local-dir "$MODEL_DIR"
  else
    local hf_url="https://huggingface.co/${MODEL_REPO}/resolve/main/${MODEL_FILE}"
    echo "[start_llama_server] Downloading $hf_url via curl..."
    curl -fL --retry 3 -C - -o "${model_path}.part" "$hf_url"
    mv "${model_path}.part" "$model_path"
  fi
}

# 1. Check if already running on HOST:PORT
if is_server_running; then
  echo "[start_llama_server] llama-server is already running on http://${HOST}:${PORT}"
  exit 0
fi

# 2. Ensure llama-server binary exists (auto-download if missing)
if ! LLAMA_BIN="$(find_llama_server)"; then
  download_llama_server
  LLAMA_BIN="$(find_llama_server)" || {
    echo "Error: Failed to locate llama-server after download in $LLAMA_DIR" >&2
    exit 1
  }
fi

# 3. Ensure GGUF model exists (auto-download if missing)
download_gguf_model
MODEL_PATH="$MODEL_DIR/$MODEL_FILE"

# 4. Start llama-server on port 9992 (default)
if [ "$MODE" = "cuda" ] || [ "$MODE" = "vulkan" ]; then
  NGL="${NGL:-99}"
else
  NGL="${NGL:-0}"
fi

LLAMA_BIN_DIR="$(dirname "$LLAMA_BIN")"
EXTRA_LIB_DIRS="$LLAMA_BIN_DIR"
if [ "$MODE" = "cuda" ]; then
  while IFS= read -r cudart_dir; do
    [ -n "$cudart_dir" ] && EXTRA_LIB_DIRS="${EXTRA_LIB_DIRS}:${cudart_dir}"
  done < <(find "$LLAMA_DIR/$MODE" "$(dirname "$LLAMA_BIN_DIR")" -maxdepth 2 -type d -name 'cudart-*' 2>/dev/null | sort -u || true)
fi
export LD_LIBRARY_PATH="${EXTRA_LIB_DIRS}:${LD_LIBRARY_PATH:-}"

CMD=(
  "$LLAMA_BIN"
  -m "$MODEL_PATH"
  --host "$HOST"
  --port "$PORT"
  -c "$CTX_SIZE"
  -ngl "$NGL"
  -np "$PARALLEL"
  -fa "$FLASH_ATTN"
  -ctk "$CACHE_TYPE_K"
  -ctv "$CACHE_TYPE_V"
  --cache-prompt
  --min-p 0.0
  --jinja
  --embedding
)

if [ "$BACKGROUND" = "1" ]; then
  mkdir -p "$(dirname "$LOG_FILE")"
  echo "[start_llama_server] Starting llama-server in background ($MODE, -ngl $NGL, -np $PARALLEL, -fa $FLASH_ATTN, -ctk $CACHE_TYPE_K, -ctv $CACHE_TYPE_V) on http://${HOST}:${PORT} ..."
  nohup "${CMD[@]}" >"$LOG_FILE" 2>&1 &
  SERVER_PID=$!
  echo "$SERVER_PID" >"$PID_FILE"

  for _ in $(seq 1 60); do
    if is_server_running; then
      echo "[start_llama_server] Ready (PID $SERVER_PID) at http://${HOST}:${PORT} (logs: $LOG_FILE)"
      exit 0
    fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "Error: llama-server exited unexpectedly. Check log: $LOG_FILE" >&2
      tail -n 30 "$LOG_FILE" >&2 || true
      exit 1
    fi
    sleep 1
  done
  echo "Warning: llama-server (PID $SERVER_PID) is still warming up. Check log: $LOG_FILE"
  exit 0
else
  echo "[start_llama_server] Starting llama-server ($MODE, -ngl $NGL, -np $PARALLEL, -fa $FLASH_ATTN, -ctk $CACHE_TYPE_K, -ctv $CACHE_TYPE_V) on http://${HOST}:${PORT} ..."
  exec "${CMD[@]}"
fi
