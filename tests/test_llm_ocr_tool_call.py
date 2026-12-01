"""Tests verifying LLM -> PaddleOCR tool calling (structured tool_calls and inline <tool_call>)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from doc_rag.config import OCRConfig
from doc_rag.llm.client import ChatResponse, ToolCall
from doc_rag.llm.tools import ImageOCRAgent, OCR_TOOL_SCHEMA, validate_llm_ocr_markdown
from doc_rag.models import ExtractedImage


class FakeOCRService:
    def __init__(self) -> None:
        self.called_paths: list[Path] = []

    def parse_image_to_markdown(
        self,
        image_path: str | Path,
        prefer_markdown_table: bool = True,
    ) -> dict[str, Any]:
        p = Path(image_path).resolve()
        self.called_paths.append(p)
        return {
            "image_path": str(p),
            "engine": "pp_structure_v3_mock",
            "has_table": True,
            "markdown": "| Metric | Value |\n| --- | --- |\n| Latency | 12ms |",
        }


class FakeToolCallingLLM:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ChatResponse:
        self.calls.append({"messages": list(messages), "tools": tools, "tool_choice": tool_choice})
        # Round 1: emit OpenAI-standard tool call for ocr_parse_image
        if len(self.calls) == 1:
            assert tools == OCR_TOOL_SCHEMA
            # Extract path from user message
            user_text = messages[-1]["content"]
            path_line = [ln for ln in user_text.splitlines() if ln.startswith("Image path:")][0]
            img_path = path_line.split("Image path:", 1)[1].strip()
            return ChatResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        id="call_ocr_1",
                        name="ocr_parse_image",
                        arguments={"image_path": img_path, "prefer_markdown_table": True},
                    )
                ],
            )
        # Round 2: verify tool response arrived and return cleaned Markdown table
        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        assert len(tool_msgs) == 1
        assert "Latency" in tool_msgs[0]["content"]
        return ChatResponse(
            content="| Metric | Value |\n| --- | --- |\n| Latency | 12ms |",
            tool_calls=[],
        )


def test_llm_invokes_paddleocr_via_tool_call(tmp_path: Path) -> None:
    img_file = tmp_path / "bench.png"
    img_file.write_bytes(b"fake-png")
    extracted = ExtractedImage(
        image_id="img_1",
        image_path=img_file,
        source_file=tmp_path / "report.pdf",
        location_label="Page 1",
    )

    fake_llm = FakeToolCallingLLM()
    fake_ocr = FakeOCRService()
    agent = ImageOCRAgent(
        llm_client=fake_llm,  # type: ignore[arg-type]
        ocr_service=fake_ocr,
        ocr_config=OCRConfig(enabled=True, use_llm_tool_calling=True, auto_fallback_unparsed=False),
    )

    md, used_tool, used_fb = agent.parse_image_via_llm_tool(extracted)
    assert used_tool is True
    assert used_fb is False
    assert len(fake_ocr.called_paths) == 1
    assert fake_ocr.called_paths[0] == img_file.resolve()
    assert "| Latency | 12ms |" in md


def test_llm_ocr_truncation_falls_back_to_clean_raw_ocr(tmp_path: Path) -> None:
    raw_table = (
        "| Domain | Grassroots | Coordinated | Embedded |\n"
        "| --- | --- | --- | --- |\n"
        "| Culture | Technical problem | Compliance problem | Core to enabling business |\n"
        "| Leadership | No central owner | Silo focused on compliance | Direct access to C-Suite, Board |\n"
        "| Technology | Basic config | Outside pressures | Business alignment and risk management |"
    )

    class RichOCRService:
        def parse_image_to_markdown(self, image_path: str | Path, prefer_markdown_table: bool = True) -> dict[str, Any]:
            return {"image_path": str(image_path), "engine": "rapidocr", "has_table": True, "markdown": raw_table}

    class TruncatingLLM:
        def __init__(self) -> None:
            self.step = 0

        def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> ChatResponse:
            self.step += 1
            if self.step == 1:
                return ChatResponse(
                    content="",
                    tool_calls=[
                        ToolCall(
                            id="call_1",
                            name="ocr_parse_image",
                            arguments={"image_path": str(tmp_path / "shm.png"), "prefer_markdown_table": True},
                        )
                    ],
                )
            # Simulate small LLM truncating mid-table with unclosed ```markdown fence
            return ChatResponse(
                content="```markdown\n| Domain | Grassroots | Coordinated | Embedded |\n| --- | --- | --- | --- |",
                tool_calls=[],
            )

    img_file = tmp_path / "shm.png"
    img_file.write_bytes(b"fake-png")
    extracted = ExtractedImage(
        image_id="img_shm",
        image_path=img_file,
        source_file=tmp_path / "shm.xlsx",
        location_label="Sheet 'Security Health Model'",
    )
    agent = ImageOCRAgent(
        llm_client=TruncatingLLM(),  # type: ignore[arg-type]
        ocr_service=RichOCRService(),
        ocr_config=OCRConfig(enabled=True, use_llm_tool_calling=True),
    )

    md, used_tool, used_fb = agent.parse_image_via_llm_tool(extracted)
    assert used_tool is True
    assert used_fb is True
    assert "```" not in md
    assert "Direct access to C-Suite, Board" in md
    assert "Business alignment and risk management" in md

    ok, _clean, issues = validate_llm_ocr_markdown(
        "```markdown\n| Domain | Grassroots |",
        raw_table,
    )
    assert ok is False
    assert "unclosed_code_fence" in issues


def test_offline_llm_server_skips_llm_and_runs_ocr_directly(tmp_path: Path) -> None:
    class OfflineLLM:
        def __init__(self) -> None:
            self.health_checks = 0
            self.chat_calls = 0

        def health_check(self) -> tuple[bool, str]:
            self.health_checks += 1
            return (False, "Connection refused at http://127.0.0.1:9992/v1")

        def chat(self, *args: Any, **kwargs: Any) -> ChatResponse:
            self.chat_calls += 1
            raise AssertionError("chat() must not be called when LLM server is offline")

    img1 = tmp_path / "img1.png"
    img2 = tmp_path / "img2.png"
    img1.write_bytes(b"fake-png-1")
    img2.write_bytes(b"fake-png-2")

    offline_llm = OfflineLLM()
    fake_ocr = FakeOCRService()
    agent = ImageOCRAgent(
        llm_client=offline_llm,  # type: ignore[arg-type]
        ocr_service=fake_ocr,
        ocr_config=OCRConfig(enabled=True, use_llm_tool_calling=True, auto_fallback_unparsed=False),
    )

    for idx, p in enumerate((img1, img2), start=1):
        extracted = ExtractedImage(
            image_id=f"img_{idx}",
            image_path=p,
            source_file=tmp_path / "doc.pdf",
            location_label=f"Page {idx}",
        )
        md, used_tool, used_fb = agent.parse_image_via_llm_tool(extracted)
        assert used_tool is False
        assert used_fb is True
        assert "| Latency | 12ms |" in md

    # Health check cached after first call; LLM chat never invoked; OCR ran directly for both images
    assert offline_llm.health_checks == 1
    assert offline_llm.chat_calls == 0
    assert len(fake_ocr.called_paths) == 2
