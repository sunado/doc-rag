"""Tool definitions and LLM tool-calling agent that invokes PaddleOCR to parse images into Markdown tables."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Protocol

from doc_rag.config import OCRConfig
from doc_rag.llm.client import LLMClient
from doc_rag.models import ExtractedImage

logger = logging.getLogger(__name__)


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
    """Orchestrates MiniCPM5 (via llama.cpp) calling PaddleOCR through OpenAI-style tool calls."""

    def __init__(
        self,
        llm_client: LLMClient,
        ocr_service: OCRBackend,
        ocr_config: OCRConfig,
    ) -> None:
        self.llm_client = llm_client
        self.ocr_service = ocr_service
        self.ocr_config = ocr_config

    def parse_image_via_llm_tool(
        self,
        image: ExtractedImage,
        surrounding_context: str = "",
        max_rounds: int = 3,
    ) -> tuple[str, bool, bool]:
        """Ask the LLM to invoke `ocr_parse_image` on `image`.

        Returns:
            (markdown_content, used_tool_call, used_fallback)
        """
        allowed_path = image.image_path.resolve()
        if not self.ocr_config.enabled:
            return ("", False, False)

        if not self.ocr_config.use_llm_tool_calling:
            res = self.ocr_service.parse_image_to_markdown(allowed_path, prefer_markdown_table=True)
            return (str(res.get("markdown", "")).strip(), False, True)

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

                # No more tool calls: return LLM's formatted Markdown if tool ran
                if tool_executed:
                    final_md = (response.content or "").strip()
                    return (final_md or last_ocr_markdown, True, False)
                break
        except Exception as exc:
            logger.warning("LLM OCR tool-calling failed for %s: %s", image.image_path.name, exc)

        if tool_executed and last_ocr_markdown:
            return (last_ocr_markdown, True, False)

        if self.ocr_config.auto_fallback_unparsed:
            logger.info("Running PaddleOCR fallback on %s", image.image_path.name)
            res = self.ocr_service.parse_image_to_markdown(allowed_path, prefer_markdown_table=True)
            return (str(res.get("markdown", "")).strip(), False, True)

        return ("", False, False)
