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

from doc_rag.config import EmbeddingConfig, LLMConfig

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
            model_file = Path(self.config.model_path)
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
            model_path = Path(self.config.model_path).expanduser().resolve()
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

        model_file = Path(self.config.model_path).expanduser().resolve()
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


class EmbeddingClient:
    """Embedding provider supporting llama.cpp `/v1/embeddings`, `fastembed`, or local hash fallback."""

    def __init__(self, config: EmbeddingConfig) -> None:
        self.config = config
        self._http = httpx.Client(timeout=60.0)
        self._fastembed_model: Any = None
        self._warned_fallback = False

    def close(self) -> None:
        self._http.close()

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        if self.config.provider == "hash":
            return [hash_embed(t, self.config.dimension) for t in texts]

        if self.config.provider == "fastembed":
            try:
                if self._fastembed_model is None:
                    from fastembed import TextEmbedding  # type: ignore[import-not-found]

                    self._fastembed_model = TextEmbedding(model_name=self.config.fastembed_model)
                vectors = [list(map(float, v)) for v in self._fastembed_model.embed(texts)]
                return [_normalize_vector(v, self.config.dimension) for v in vectors]
            except Exception as exc:
                if not self.config.fallback_to_hash:
                    raise
                if not self._warned_fallback:
                    logger.warning("fastembed failed (%s); falling back to local hash embeddings.", exc)
                    self._warned_fallback = True
                return [hash_embed(t, self.config.dimension) for t in texts]

        # Default: llama-server `/v1/embeddings`
        try:
            url = f"{self.config.base_url.rstrip('/')}/embeddings"
            headers = {"Content-Type": "application/json"}
            if self.config.api_key:
                headers["Authorization"] = f"Bearer {self.config.api_key}"
            resp = self._http.post(
                url,
                json={"model": self.config.model, "input": texts},
                headers=headers,
            )
            resp.raise_for_status()
            data = resp.json().get("data") or []
            data.sort(key=lambda item: item.get("index", 0))
            vectors = [list(map(float, item["embedding"])) for item in data]
            if len(vectors) != len(texts):
                raise RuntimeError("Embedding count mismatch from llama-server")
            return [_normalize_vector(v, self.config.dimension) for v in vectors]
        except Exception as exc:
            if not self.config.fallback_to_hash:
                raise
            if not self._warned_fallback:
                logger.warning(
                    "llama-server embeddings unavailable (%s); falling back to deterministic hash embeddings.",
                    exc,
                )
                self._warned_fallback = True
            return [hash_embed(t, self.config.dimension) for t in texts]

    def embed_one(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]
