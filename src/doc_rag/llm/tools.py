"""Tool definitions and LLM tool-calling agent that invokes PaddleOCR to parse images into Markdown tables."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Protocol

from doc_rag.config import OCRConfig
from doc_rag.llm.client import LLMClient
from doc_rag.models import ExtractedImage
from doc_rag.ocr.paddle_ocr import postprocess_ocr_markdown

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[A-Za-z0-9]{2,}|[\u4e00-\u9fff]+")


def validate_llm_ocr_markdown(
    llm_markdown: str,
    raw_ocr_markdown: str,
) -> tuple[bool, str, list[str]]:
    """Post-process LLM OCR output and verify it did not truncate, duplicate, or corrupt raw OCR content.

    Returns:
        (is_valid, cleaned_markdown, issues)
    """
    issues: list[str] = []
    raw_text = (llm_markdown or "").strip()
    clean_raw_ocr = postprocess_ocr_markdown(raw_ocr_markdown)
    clean_llm = postprocess_ocr_markdown(raw_text)

    if not clean_llm:
        return (False, clean_raw_ocr, ["empty_llm_output"])

    if not clean_raw_ocr:
        return (True, clean_llm, [])

    # Detect unclosed markdown fences (strong indicator of max_tokens truncation)
    if raw_text.count("```") % 2 == 1:
        issues.append("unclosed_code_fence")

    # Compare alphanumeric token recall against raw OCR text
    raw_tokens = _TOKEN_RE.findall(clean_raw_ocr.lower())
    llm_tokens = _TOKEN_RE.findall(clean_llm.lower())
    if raw_tokens:
        raw_unique = set(raw_tokens)
        llm_unique = set(llm_tokens)
        recall = len(raw_unique & llm_unique) / len(raw_unique)
        if recall < 0.72:
            issues.append(f"low_token_recall({recall:.2f})")

        # Detect severe repetition / duplication loops (e.g. LLM emitting the same table twice)
        token_ratio = len(llm_tokens) / max(1, len(raw_tokens))
        if token_ratio > 1.65 and len(llm_tokens) - len(raw_tokens) > 25:
            issues.append(f"excessive_duplication(ratio={token_ratio:.2f})")

    # Detect severe truncation by character length
    if len(clean_raw_ocr) >= 120 and len(clean_llm) < len(clean_raw_ocr) * 0.45:
        issues.append(f"severe_truncation({len(clean_llm)}/{len(clean_raw_ocr)})")

    if issues:
        return (False, clean_llm, issues)
    return (True, clean_llm, [])


class OCRBackend(Protocol):
    def parse_image_to_markdown(
        self,
        image_path: str | Path,
        prefer_markdown_table: bool = True,
    ) -> dict[str, Any]: ...


OCR_TOOL_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "ocr_parse_image",
            "description": (
                "Run PaddleOCR on an extracted document image and return its text and tables "
                "formatted as GitHub-Flavored Markdown (with Markdown tables when tabular data is present)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "image_path": {
                        "type": "string",
                        "description": "Exact filesystem path of the image to parse with PaddleOCR.",
                    },
                    "prefer_markdown_table": {
                        "type": "boolean",
                        "description": "When true, format detected grids/tables as Markdown tables.",
                        "default": True,
                    },
                },
                "required": ["image_path"],
            },
        },
    }
]


_OCR_SYSTEM_PROMPT = (
    "You are a document ingestion assistant. "
    "Whenever you are given an extracted image path from a document, you MUST call the "
    "`ocr_parse_image` tool with the exact `image_path` provided and `prefer_markdown_table=true`. "
    "After receiving the tool output, return ONLY clean Markdown representing the parsed image content "
    "(keeping all Markdown tables accurate and intact, without inventing numbers or adding extra commentary)."
)


class ImageOCRAgent:
    """Orchestrates MiniCPM5 (via llama.cpp) calling PaddleOCR through OpenAI-style tool calls.

    Automatically checks whether the LLM server is online; if offline, runs local OCR directly
    without depending on the LLM server.
    """

    def __init__(
        self,
        llm_client: LLMClient | None,
        ocr_service: OCRBackend,
        ocr_config: OCRConfig,
    ) -> None:
        self.llm_client = llm_client
        self.ocr_service = ocr_service
        self.ocr_config = ocr_config
        self._llm_available: bool | None = None

    def _is_llm_online(self) -> bool:
        """Check (and cache) whether the configured LLM server is reachable."""
        if self._llm_available is not None:
            return self._llm_available
        if self.llm_client is None:
            self._llm_available = False
            return False

        # Allow lightweight test stubs that only implement `.chat(...)`
        health_fn = getattr(self.llm_client, "health_check", None)
        if not callable(health_fn):
            self._llm_available = True
            return True

        llm_cfg = getattr(self.llm_client, "config", None)
        if getattr(llm_cfg, "auto_start_server", False):
            self._llm_available = True
            return True

        try:
            ok, msg = health_fn()
        except Exception as exc:
            ok, msg = False, str(exc)

        self._llm_available = bool(ok)
        if not self._llm_available:
            logger.info(
                "LLM server offline (%s); running local OCR directly without LLM tool calling.",
                msg,
            )
        return self._llm_available

    def parse_image_via_llm_tool(
        self,
        image: ExtractedImage,
        surrounding_context: str = "",
        max_rounds: int = 3,
    ) -> tuple[str, bool, bool]:
        """Ask the LLM to invoke `ocr_parse_image` on `image`, or run OCR directly if LLM is offline.

        Returns:
            (markdown_content, used_tool_call, used_fallback)
        """
        allowed_path = image.image_path.resolve()
        if not self.ocr_config.enabled:
            return ("", False, False)

        if not self.ocr_config.use_llm_tool_calling or not self._is_llm_online():
            res = self.ocr_service.parse_image_to_markdown(allowed_path, prefer_markdown_table=True)
            return (postprocess_ocr_markdown(str(res.get("markdown", ""))), False, True)

        user_prompt = (
            f"Document: {image.source_file.name}\n"
            f"Location: {image.location_label}\n"
            f"Image path: {allowed_path.as_posix()}\n"
        )
        if image.caption:
            user_prompt += f"Caption: {image.caption}\n"
        if surrounding_context.strip():
            user_prompt += f"\nSurrounding context:\n{surrounding_context.strip()[:500]}\n"
        user_prompt += (
            "\nCall `ocr_parse_image` on this image path now, then output the cleaned Markdown content "
            "(preserving Markdown tables)."
        )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": _OCR_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        tool_executed = False
        last_ocr_markdown = ""

        try:
            for round_idx in range(max_rounds):
                # Force tool use on the first round if supported, then allow normal text synthesis
                choice: str | dict[str, Any] = (
                    {"type": "function", "function": {"name": "ocr_parse_image"}}
                    if round_idx == 0 and not tool_executed
                    else "auto"
                )
                try:
                    response = self.llm_client.chat(
                        messages=messages,
                        tools=OCR_TOOL_SCHEMA,
                        tool_choice=choice,
                        temperature=0.0,
                    )
                except Exception:
                    # Some llama-server templates reject object `tool_choice`; retry with "auto"
                    if choice != "auto":
                        response = self.llm_client.chat(
                            messages=messages,
                            tools=OCR_TOOL_SCHEMA,
                            tool_choice="auto",
                            temperature=0.0,
                        )
                    else:
                        raise

                if response.tool_calls:
                    assistant_msg: dict[str, Any] = {
                        "role": "assistant",
                        "content": response.content or "",
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                                },
                            }
                            for tc in response.tool_calls
                        ],
                    }
                    messages.append(assistant_msg)

                    for tc in response.tool_calls:
                        if tc.name != "ocr_parse_image":
                            tool_payload = {"error": f"Unknown tool: {tc.name}"}
                        else:
                            req_path_raw = str(tc.arguments.get("image_path") or "")
                            prefer_table = bool(tc.arguments.get("prefer_markdown_table", True))
                            # Validate path security: only allow the extracted image we requested
                            req_path = Path(req_path_raw).expanduser()
                            target_path = allowed_path if (
                                not req_path_raw
                                or req_path.name == allowed_path.name
                                or req_path.resolve() == allowed_path
                            ) else None

                            if target_path is None:
                                tool_payload = {
                                    "error": f"Access denied for image_path '{req_path_raw}'. Use '{allowed_path.as_posix()}'."
                                }
                            else:
                                ocr_res = self.ocr_service.parse_image_to_markdown(
                                    target_path,
                                    prefer_markdown_table=prefer_table,
                                )
                                tool_executed = True
                                last_ocr_markdown = str(ocr_res.get("markdown", "")).strip()
                                tool_payload = ocr_res

                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.id,
                                "name": tc.name,
                                "content": json.dumps(tool_payload, ensure_ascii=False),
                            }
                        )
                    continue

                # No more tool calls: post-process and validate LLM's formatted Markdown against raw OCR
                if tool_executed:
                    raw_llm_md = (response.content or "").strip()
                    clean_raw_ocr = postprocess_ocr_markdown(last_ocr_markdown)
                    is_valid, cleaned_md, issues = validate_llm_ocr_markdown(raw_llm_md, clean_raw_ocr)
                    if is_valid:
                        return (cleaned_md or clean_raw_ocr, True, False)

                    logger.warning(
                        "LLM OCR formatting degraded %s (%s); attempting stronger-model retry or clean OCR fallback.",
                        image.image_path.name,
                        ", ".join(issues),
                    )
                    retry_md = self._retry_cleanup_with_stronger_llm(
                        image=image,
                        raw_ocr_markdown=clean_raw_ocr,
                        surrounding_context=surrounding_context,
                    )
                    if retry_md:
                        retry_ok, retry_clean, retry_issues = validate_llm_ocr_markdown(retry_md, clean_raw_ocr)
                        if retry_ok:
                            return (retry_clean, True, False)
                        logger.warning(
                            "Stronger LLM OCR retry still failed validation for %s (%s); using post-processed raw OCR.",
                            image.image_path.name,
                            ", ".join(retry_issues),
                        )
                    return (clean_raw_ocr, True, True)
                break
        except Exception as exc:
            logger.warning("LLM OCR tool-calling failed for %s: %s", image.image_path.name, exc)
            # If the LLM server became unreachable, avoid retrying it on remaining images in this session
            err_low = str(exc).lower()
            if any(k in err_low for k in ("connection refused", "connecterror", "timed out", "unreachable", "failed to establish")):
                self._llm_available = False

        if tool_executed and last_ocr_markdown:
            return (postprocess_ocr_markdown(last_ocr_markdown), True, True)

        if self.ocr_config.auto_fallback_unparsed:
            logger.info("Running PaddleOCR fallback on %s", image.image_path.name)
            res = self.ocr_service.parse_image_to_markdown(allowed_path, prefer_markdown_table=True)
            return (postprocess_ocr_markdown(str(res.get("markdown", ""))), False, True)

        return ("", False, False)

    def _retry_cleanup_with_stronger_llm(
        self,
        *,
        image: ExtractedImage,
        raw_ocr_markdown: str,
        surrounding_context: str = "",
    ) -> str:
        """Optionally retry OCR Markdown cleanup with a stronger configured LLM model/endpoint."""
        retry_model = (self.ocr_config.retry_llm_model or "").strip()
        retry_url = (self.ocr_config.retry_llm_base_url or "").strip()
        if not retry_model and not retry_url:
            return ""
        base_cfg = getattr(self.llm_client, "config", None)
        if base_cfg is None:
            return ""

        retry_cfg = base_cfg.model_copy(
            update={
                "model": retry_model or base_cfg.model,
                "base_url": retry_url or base_cfg.base_url,
                "max_tokens": max(base_cfg.max_tokens, 3072),
            }
        )
        prompt = (
            f"Clean and align the following OCR Markdown extracted from `{image.source_file.name}` "
            f"({image.location_label}). Preserve EVERY row, cell, and word verbatim — do NOT summarize, "
            f"truncate, duplicate, or wrap output in code fences.\n\n"
        )
        if surrounding_context.strip():
            prompt += f"Context:\n{surrounding_context.strip()[:300]}\n\n"
        prompt += f"Raw OCR Markdown:\n{raw_ocr_markdown}"

        try:
            with LLMClient(retry_cfg) as stronger_llm:
                resp = stronger_llm.chat(
                    messages=[
                        {"role": "system", "content": _OCR_SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.0,
                    max_tokens=retry_cfg.max_tokens,
                )
                return (resp.content or "").strip()
        except Exception as exc:
            logger.warning("Stronger LLM retry failed for %s: %s", image.image_path.name, exc)
            return ""
