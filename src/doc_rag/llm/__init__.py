"""LLM (llama.cpp) and tool-calling agents for doc-rag."""

from doc_rag.llm.client import EmbeddingClient, LLMClient, ChatResponse, ToolCall
from doc_rag.llm.tools import ImageOCRAgent, OCR_TOOL_SCHEMA

__all__ = [
    "ChatResponse",
    "EmbeddingClient",
    "ImageOCRAgent",
    "LLMClient",
    "OCR_TOOL_SCHEMA",
    "ToolCall",
]
