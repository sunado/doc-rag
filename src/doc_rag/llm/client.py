"""Unified llama.cpp LLM client (llama-server HTTP & llama-cpp-python) and embedding client.

Works across Windows & Linux, CPU-only & CUDA, tuned for MiniCPM5 4-bit GGUF models.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from doc_rag.config import EmbeddingConfig, LLMConfig, resolve_project_path

logger = logging.getLogger(__name__)

_INLINE_TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*(\{.*?\})\s*</tool_call>",
    re.DOTALL | re.IGNORECASE,
)
_WORD_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")


@dataclass(slots=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(slots=True)
class ChatResponse:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)


def _parse_json_args(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        text = raw_args.strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
            return parsed if isinstance(parsed, dict) else {"value": parsed}
        except json.JSONDecodeError:
            return {}
    return {}


def _extract_inline_tool_calls(content: str) -> list[ToolCall]:
    """Fallback parser for small GGUF models that emit `<tool_call>{...}</tool_call>` in content."""
    calls: list[ToolCall] = []
    for idx, match in enumerate(_INLINE_TOOL_CALL_RE.finditer(content or ""), start=1):
        try:
            payload = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and payload.get("name"):
            calls.append(
                ToolCall(
                    id=f"inline_call_{idx}",
                    name=str(payload["name"]),
                    arguments=_parse_json_args(payload.get("arguments", {})),
                )
            )
    return calls


class LLMClient:
    """Standard llama.cpp client supporting OpenAI-compatible `llama-server` and `llama-cpp-python`."""

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self._http = httpx.Client(
            timeout=config.timeout_seconds,
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
        )
        self._local_llm: Any = None
        self._server_proc: subprocess.Popen[bytes] | None = None
        self._lock = threading.Lock()
        self._response_format_supported = True
        self._chat_template_kwargs_supported = True

    def close(self) -> None:
        self._http.close()
        if self._server_proc is not None and self._server_proc.poll() is None:
            self._server_proc.terminate()
            self._server_proc = None

    def __enter__(self) -> "LLMClient":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _server_root(self) -> str:
        base = self.config.base_url.rstrip("/")
        if base.endswith("/v1"):
            return base[:-3]
        return base

    def health_check(self) -> tuple[bool, str]:
        """Check whether the configured llama.cpp backend is ready."""
        if self.config.backend == "llama-cpp-python":
            model_file = resolve_project_path(self.config.model_path)
            try:
                import llama_cpp  # type: ignore[import-not-found]  # noqa: F401
            except ImportError:
                return False, "llama-cpp-python is not installed."
            if not model_file.exists():
                return False, f"GGUF model file not found: {model_file}"
            return True, f"llama-cpp-python ready ({model_file.name}, device={self.config.device})"

        # Standard llama-server HTTP check
        try:
            resp = self._http.get(f"{self._server_root()}/health", timeout=5.0)
            if resp.status_code == 200:
                return True, f"llama-server reachable at {self.config.base_url}"
            # Some OpenAI-compatible servers expose /v1/models instead of /health
            resp2 = self._http.get(f"{self.config.base_url.rstrip('/')}/models", timeout=5.0)
            if resp2.status_code == 200:
                return True, f"OpenAI-compatible server reachable at {self.config.base_url}"
            return False, f"Server returned HTTP {resp.status_code}"
        except Exception as exc:
            return False, f"Cannot connect to llama-server at {self.config.base_url}: {exc}"

    def ensure_server_running(self) -> None:
        """Optionally launch `llama-server` locally if `auto_start_server=True`."""
        if self.config.backend != "llama-server" or not self.config.auto_start_server:
            return
        with self._lock:
            ok, _ = self.health_check()
            if ok:
                return

            binary = shutil.which(self.config.llama_server_bin)
            if not binary:
                raise RuntimeError(
                    f"auto_start_server is enabled, but '{self.config.llama_server_bin}' was not found on PATH."
                )
            model_path = resolve_project_path(self.config.model_path)
            if not model_path.exists():
                raise FileNotFoundError(f"GGUF model not found for auto-start: {model_path}")

            parsed = urlparse(self.config.base_url)
            host = parsed.hostname or "127.0.0.1"
            port = parsed.port or 9992
            slots = self.config.effective_parallel_slots()
            ctx_size = max(self.config.context_size, 4096 * slots) if slots > 1 else self.config.context_size
            cmd = [
                binary,
                "-m",
                str(model_path),
                "--host",
                host,
                "--port",
                str(port),
                "-c",
                str(ctx_size),
                "-ngl",
                str(self.config.effective_gpu_layers()),
                "-np",
                str(slots),
                "-fa",
                str(self.config.flash_attn),
                "-ctk",
                self.config.effective_cache_type_k(),
                "-ctv",
                self.config.effective_cache_type_v(),
                "--cache-prompt",
                "--min-p",
                str(self.config.min_p),
                "--reasoning",
                "on" if self.config.enable_thinking else "off",
                "--jinja",
            ]
            logger.info("Starting llama-server: %s", " ".join(cmd))
            self._server_proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            deadline = time.time() + 45.0
            while time.time() < deadline:
                ok, _ = self.health_check()
                if ok:
                    return
                time.sleep(0.5)
            raise RuntimeError("Timed out waiting for auto-started llama-server to become healthy.")

    def _init_local_llama(self) -> Any:
        if self._local_llm is not None:
            return self._local_llm
        try:
            from llama_cpp import Llama  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "backend='llama-cpp-python' requires installing `llama-cpp-python`. "
                "Alternatively use the default backend='llama-server' with standard llama.cpp binaries."
            ) from exc

        model_file = resolve_project_path(self.config.model_path)
        if not model_file.exists():
            raise FileNotFoundError(f"GGUF model file not found: {model_file}")

        self._local_llm = Llama(
            model_path=str(model_file),
            n_ctx=self.config.context_size,
            n_gpu_layers=self.config.effective_gpu_layers(),
            verbose=False,
        )
        return self._local_llm

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> ChatResponse:
        """Run a chat completion with optional OpenAI-style tool calling or JSON schema via llama.cpp."""
        temp = self.config.temperature if temperature is None else temperature
        max_tok = self.config.max_tokens if max_tokens is None else max_tokens

        if self.config.backend == "llama-cpp-python":
            with self._lock:
                llm = self._init_local_llama()
                kwargs: dict[str, Any] = {
                    "messages": messages,
                    "temperature": temp,
                    "max_tokens": max_tok,
                    "min_p": self.config.min_p,
                }
                if tools:
                    kwargs["tools"] = tools
                    kwargs["tool_choice"] = tool_choice or "auto"
                if response_format and self._response_format_supported:
                    kwargs["response_format"] = response_format
                try:
                    raw = llm.create_chat_completion(**kwargs)
                except (TypeError, ValueError):
                    if "response_format" not in kwargs:
                        raise
                    self._response_format_supported = False
                    kwargs.pop("response_format", None)
                    raw = llm.create_chat_completion(**kwargs)
                return self._parse_openai_response(raw)

        self.ensure_server_running()
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": temp,
            "max_tokens": max_tok,
            "min_p": self.config.min_p,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = tool_choice or "auto"
        use_rf = bool(response_format and self._response_format_supported)
        if use_rf:
            payload["response_format"] = response_format
        use_ctk = bool(not self.config.enable_thinking and self._chat_template_kwargs_supported)
        if use_ctk:
            payload["chat_template_kwargs"] = {"enable_thinking": False}

        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        url = f"{self.config.base_url.rstrip('/')}/chat/completions"
        resp = self._http.post(url, json=payload, headers=headers)
        if use_rf and resp.status_code in (400, 422):
            logger.debug(
                "LLM server rejected response_format (HTTP %s); retrying without schema constraint.",
                resp.status_code,
            )
            self._response_format_supported = False
            payload.pop("response_format", None)
            resp = self._http.post(url, json=payload, headers=headers)
        if use_ctk and resp.status_code in (400, 422):
            logger.debug(
                "LLM server rejected chat_template_kwargs (HTTP %s); retrying without enable_thinking override.",
                resp.status_code,
            )
            self._chat_template_kwargs_supported = False
            payload.pop("chat_template_kwargs", None)
            resp = self._http.post(url, json=payload, headers=headers)
        resp.raise_for_status()
        return self._parse_openai_response(resp.json())

    @staticmethod
    def _parse_openai_response(raw: dict[str, Any]) -> ChatResponse:
        choices = raw.get("choices") or []
        if not choices:
            return ChatResponse(content="", tool_calls=[], raw=raw)
        message = choices[0].get("message") or {}
        content = message.get("content") or ""

        parsed_calls: list[ToolCall] = []
        for idx, tc in enumerate(message.get("tool_calls") or [], start=1):
            fn = tc.get("function") or {}
            name = str(fn.get("name") or "")
            if not name:
                continue
            parsed_calls.append(
                ToolCall(
                    id=str(tc.get("id") or f"call_{idx}"),
                    name=name,
                    arguments=_parse_json_args(fn.get("arguments")),
                )
            )

        if not parsed_calls and content:
            parsed_calls = _extract_inline_tool_calls(content)

        return ChatResponse(content=content, tool_calls=parsed_calls, raw=raw)


def _normalize_vector(vec: list[float], target_dim: int) -> list[float]:
    if len(vec) > target_dim:
        vec = vec[:target_dim]
    elif len(vec) < target_dim:
        vec = vec + [0.0] * (target_dim - len(vec))
    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0.0:
        return [v / norm for v in vec]
    return vec


def hash_embed(text: str, dimension: int) -> list[float]:
    """Deterministic local feature-hashing embedding (unigrams + bigrams + char trigrams)."""
    vec = [0.0] * dimension
    tokens = _WORD_RE.findall(text.lower())
    if not tokens:
        return vec

    features: list[str] = list(tokens)
    for i in range(len(tokens) - 1):
        features.append(f"{tokens[i]}_{tokens[i + 1]}")
    for tok in tokens:
        if len(tok) >= 4:
            for i in range(len(tok) - 2):
                features.append(f"#{tok[i:i + 3]}")

    for feat in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        h = int.from_bytes(digest, "little")
        bucket = h % dimension
        sign = 1.0 if ((h >> 63) & 1) == 0 else -1.0
        vec[bucket] += sign

    return _normalize_vector(vec, dimension)


_NOMIC_PREFIXES = ("search_query:", "search_document:", "clustering:", "classification:")
_E5_PREFIXES = ("query:", "passage:")
_INSTRUCT_QUERY_PREFIX = (
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "
)
_LLAMA_EMBED_BATCH_SIZE = 32

_KNOWN_EMBED_DIMS: tuple[tuple[str, int], ...] = (
    ("harrier-oss-v1-270m", 640),
    ("harrier-oss-v1-0.6b", 1024),
    ("qwen3-embedding-0.6b", 1024),
    ("qwen3-embedding-4b", 2560),
    ("bge-m3", 1024),
    ("embeddinggemma", 768),
    ("nomic-embed-text", 768),
)


def _prepare_embedding_inputs(model_name: str, texts: list[str], *, is_query: bool = False) -> list[str]:
    """Apply required asymmetric task prefixes for retrieval embedding models."""
    model_low = (model_name or "").lower()
    if "harrier" in model_low or "qwen3-embedding" in model_low or "qwen3_embedding" in model_low:
        if is_query:
            return [
                t if t.lstrip().startswith("Instruct:") else f"{_INSTRUCT_QUERY_PREFIX}{t}"
                for t in texts
            ]
        return texts
    if "embeddinggemma" in model_low:
        prefix = "task: search result | query: " if is_query else "title: none | text: "
        return [
            t if t.lstrip().startswith(("task:", "title:")) else f"{prefix}{t}"
            for t in texts
        ]
    if "nomic" in model_low:
        prefix = "search_query: " if is_query else "search_document: "
        return [
            t if t.lstrip().lower().startswith(_NOMIC_PREFIXES) else f"{prefix}{t}"
            for t in texts
        ]
    if "e5" in model_low:
        prefix = "query: " if is_query else "passage: "
        return [
            t if t.lstrip().lower().startswith(_E5_PREFIXES) else f"{prefix}{t}"
            for t in texts
        ]
    if is_query and "bge" in model_low and "m3" not in model_low:
        return [f"Represent this sentence for searching relevant passages: {t}" for t in texts]
    return texts


def _is_context_overflow_error(exc: httpx.HTTPStatusError) -> bool:
    """Return True when llama-server rejects an embedding input for exceeding context/batch limits."""
    status = exc.response.status_code
    if status not in (400, 413, 500):
        return False
    body = (exc.response.text or "").lower()
    return any(
        marker in body
        for marker in (
            "too large",
            "exceeds",
            "context size",
            "batch size",
            "n_ctx",
            "n_ubatch",
            "physical batch",
            "max token",
        )
    )


def _resolve_fastembed_dimension(model_name: str) -> int | None:
    """Look up the native vector dimension of a supported FastEmbed model, if available."""
    try:
        from fastembed import TextEmbedding  # type: ignore[import-not-found]

        for info in TextEmbedding.list_supported_models():
            if str(info.get("model", "")).lower() == model_name.strip().lower():
                dim = info.get("dim")
                if isinstance(dim, int) and dim > 0:
                    return dim
    except Exception:
        pass
    return None


class EmbeddingClient:
    """Embedding provider supporting local FastEmbed ONNX (default), SentenceTransformers, llama-server, or hash fallback."""

    def __init__(self, config: EmbeddingConfig) -> None:
        self.config = config
        self._http = httpx.Client(timeout=60.0)
        self._fastembed_model: Any = None
        self._st_model: Any = None
        self._warned_fallback = False
        self.active_provider: str = config.provider
        self.active_model: str = self._configured_model_name()
        self.used_fallback: bool = False

    def _configured_model_name(self) -> str:
        if self.config.provider == "fastembed":
            return self.config.fastembed_model
        if self.config.provider == "sentence-transformers":
            return self.config.sentence_transformers_model
        if self.config.provider == "hash":
            return f"hash-{self.config.dimension}d"
        return self.config.model

    def resolve_dimension(self) -> int:
        """Return the native dimension for the configured embedding model when known or probed."""
        if self.config.provider == "fastembed":
            native = _resolve_fastembed_dimension(self.config.fastembed_model)
            if native is not None:
                return native
        if self.config.provider == "llama-server":
            # Live probe guarantees exact match with whatever GGUF is actually loaded on :9993
            try:
                url = f"{self.config.base_url.rstrip('/')}/embeddings"
                headers = {"Content-Type": "application/json"}
                if self.config.api_key:
                    headers["Authorization"] = f"Bearer {self.config.api_key}"
                vecs = self._post_llama_embeddings(url, headers, ["dimension probe"])
                if vecs and len(vecs[0]) > 0:
                    return len(vecs[0])
            except Exception:
                pass
            model_low = (self.config.model or "").lower()
            for key, dim in _KNOWN_EMBED_DIMS:
                if key in model_low:
                    return dim
        return self.config.dimension

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "EmbeddingClient":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _embed_with_fastembed(self, texts: list[str], *, is_query: bool = False) -> list[list[float]]:
        if self._fastembed_model is None:
            from fastembed import TextEmbedding  # type: ignore[import-not-found]

            kwargs: dict[str, Any] = {"model_name": self.config.fastembed_model}
            if self.config.cache_dir:
                cache_path = resolve_project_path(self.config.cache_dir)
                cache_path.mkdir(parents=True, exist_ok=True)
                kwargs["cache_dir"] = str(cache_path)
            self._fastembed_model = TextEmbedding(**kwargs)

        if is_query and hasattr(self._fastembed_model, "query_embed"):
            raw_vecs = self._fastembed_model.query_embed(texts)
        elif not is_query and hasattr(self._fastembed_model, "passage_embed"):
            raw_vecs = self._fastembed_model.passage_embed(texts)
        else:
            raw_vecs = self._fastembed_model.embed(texts)

        vectors = [list(map(float, v)) for v in raw_vecs]
        self.active_provider = "fastembed"
        self.active_model = self.config.fastembed_model
        return [_normalize_vector(v, self.config.dimension) for v in vectors]

    def _embed_with_sentence_transformers(self, texts: list[str], *, is_query: bool = False) -> list[list[float]]:
        if self._st_model is None:
            from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]

            kwargs: dict[str, Any] = {}
            if self.config.cache_dir:
                cache_path = resolve_project_path(self.config.cache_dir)
                cache_path.mkdir(parents=True, exist_ok=True)
                kwargs["cache_folder"] = str(cache_path)

            # Resolve PyTorch dtype (default "float32" avoids slow CPU bfloat16 emulation)
            try:
                import torch  # type: ignore[import-not-found]

                dtype_pref = (self.config.dtype or "float32").strip().lower()
                dtype_map = {
                    "float32": torch.float32,
                    "float16": torch.float16,
                    "bfloat16": torch.bfloat16,
                }
                if dtype_pref in dtype_map:
                    kwargs["model_kwargs"] = {"dtype": dtype_map[dtype_pref]}
                elif dtype_pref == "auto":
                    has_accel = torch.cuda.is_available() or (
                        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
                    )
                    if not has_accel:
                        kwargs["model_kwargs"] = {"dtype": torch.float32}
            except Exception:
                pass

            try:
                self._st_model = SentenceTransformer(self.config.sentence_transformers_model, **kwargs)
            except TypeError:
                kwargs.pop("model_kwargs", None)
                self._st_model = SentenceTransformer(self.config.sentence_transformers_model, **kwargs)

        prepared = _prepare_embedding_inputs(
            self.config.sentence_transformers_model,
            texts,
            is_query=is_query,
        )

        arr = self._st_model.encode(prepared, normalize_embeddings=True, show_progress_bar=False)
        vectors = [list(map(float, row)) for row in arr]
        self.active_provider = "sentence-transformers"
        self.active_model = self.config.sentence_transformers_model
        return [_normalize_vector(v, self.config.dimension) for v in vectors]

    def _post_llama_embeddings(self, url: str, headers: dict[str, str], batch: list[str]) -> list[list[float]]:
        resp = self._http.post(
            url,
            json={"model": self.config.model, "input": batch},
            headers=headers,
        )
        resp.raise_for_status()
        data = resp.json().get("data") or []
        data.sort(key=lambda item: item.get("index", 0))
        vectors = [list(map(float, item["embedding"])) for item in data]
        if len(vectors) != len(batch):
            raise RuntimeError("Embedding count mismatch from llama-server")
        return vectors

    def _embed_single_llama_with_truncation(
        self,
        url: str,
        headers: dict[str, str],
        text: str,
    ) -> list[float]:
        """Embed an oversized chunk via overlapping sub-window mean-pooling (preserves tail text)."""
        try:
            return self._post_llama_embeddings(url, headers, [text])[0]
        except httpx.HTTPStatusError as exc:
            if not _is_context_overflow_error(exc) or len(text) <= 128:
                raise

        # Shrink window size until a slice fits, then mean-pool overlapping windows across the full chunk
        win_len = max(128, int(len(text) * 0.65))
        for _ in range(8):
            try:
                first_vec = self._post_llama_embeddings(url, headers, [text[:win_len]])[0]
            except httpx.HTTPStatusError as exc:
                if not _is_context_overflow_error(exc) or win_len <= 128:
                    raise
                win_len = max(128, int(win_len * 0.72))
                continue

            if win_len >= len(text):
                return first_vec

            overlap = min(120, win_len // 5)
            step = max(64, win_len - overlap)
            windows = [text[pos : pos + win_len] for pos in range(step, len(text), step) if text[pos : pos + win_len].strip()]
            vecs: list[list[float]] = [first_vec]
            for w in windows[:8]:
                try:
                    vecs.append(self._post_llama_embeddings(url, headers, [w])[0])
                except httpx.HTTPStatusError as w_exc:
                    if _is_context_overflow_error(w_exc):
                        vecs.append(self._post_llama_embeddings(url, headers, [w[: max(128, int(len(w) * 0.7))]])[0])
                    else:
                        raise
            dim = len(vecs[0])
            mean_vec = [sum(v[i] for v in vecs) / len(vecs) for i in range(dim)]
            logger.debug(
                "Mean-pooled %d sub-windows (win=%d chars) for oversized %d-char input on %s.",
                len(vecs),
                win_len,
                len(text),
                self.config.model,
            )
            return mean_vec
        return self._post_llama_embeddings(url, headers, [text[:128]])[0]

    def _embed_with_llama_server(self, texts: list[str], *, is_query: bool = False) -> list[list[float]]:
        url = f"{self.config.base_url.rstrip('/')}/embeddings"
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        prepared = _prepare_embedding_inputs(self.config.model, texts, is_query=is_query)
        all_vectors: list[list[float]] = []

        for start in range(0, len(prepared), _LLAMA_EMBED_BATCH_SIZE):
            batch = prepared[start : start + _LLAMA_EMBED_BATCH_SIZE]
            try:
                batch_vecs = self._post_llama_embeddings(url, headers, batch)
            except httpx.HTTPStatusError as exc:
                if not _is_context_overflow_error(exc):
                    raise
                # Isolate and truncate only the oversized item(s) so the batch still uses llama-server
                batch_vecs = [
                    self._embed_single_llama_with_truncation(url, headers, item)
                    for item in batch
                ]
            all_vectors.extend(batch_vecs)

        self.active_provider = "llama-server"
        self.active_model = self.config.model
        return [_normalize_vector(v, self.config.dimension) for v in all_vectors]

    def _fallback_embed(self, texts: list[str], reason: Exception, *, is_query: bool = False) -> list[list[float]]:
        if self.config.provider != "fastembed" and self.config.fallback_to_fastembed:
            try:
                vecs = self._embed_with_fastembed(texts, is_query=is_query)
                self.used_fallback = True
                if not self._warned_fallback:
                    logger.warning(
                        "%s embeddings unavailable (%s); falling back to local FastEmbed (%s).",
                        self.config.provider,
                        reason,
                        self.config.fastembed_model,
                    )
                    self._warned_fallback = True
                return vecs
            except Exception as fe_exc:
                logger.debug("FastEmbed fallback also unavailable: %s", fe_exc)

        if not self.config.fallback_to_hash:
            raise reason
        if not self._warned_fallback:
            logger.warning(
                "%s embeddings unavailable (%s); falling back to deterministic hash embeddings.",
                self.config.provider,
                reason,
            )
            self._warned_fallback = True
        self.active_provider = "hash"
        self.active_model = f"hash-{self.config.dimension}d"
        self.used_fallback = True
        return [hash_embed(t, self.config.dimension) for t in texts]

    def embed_texts(self, texts: list[str], *, is_query: bool = False) -> list[list[float]]:
        if not texts:
            return []

        if self.config.provider == "hash":
            self.active_provider = "hash"
            self.active_model = f"hash-{self.config.dimension}d"
            return [hash_embed(t, self.config.dimension) for t in texts]

        if self.config.provider == "fastembed":
            try:
                return self._embed_with_fastembed(texts, is_query=is_query)
            except Exception as exc:
                return self._fallback_embed(texts, exc, is_query=is_query)

        if self.config.provider == "sentence-transformers":
            try:
                return self._embed_with_sentence_transformers(texts, is_query=is_query)
            except Exception as exc:
                return self._fallback_embed(texts, exc, is_query=is_query)

        # llama-server `/v1/embeddings`
        try:
            return self._embed_with_llama_server(texts, is_query=is_query)
        except Exception as exc:
            return self._fallback_embed(texts, exc, is_query=is_query)

    def embed_one(self, text: str, *, is_query: bool = False) -> list[float]:
        return self.embed_texts([text], is_query=is_query)[0]

    def embed_query(self, query: str) -> list[float]:
        """Embed a search query (applying asymmetric query prefixes for retrieval models)."""
        return self.embed_one(query, is_query=True)

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        """Embed document chunks/passages (applying asymmetric passage prefixes when supported)."""
        return self.embed_texts(texts, is_query=False)
