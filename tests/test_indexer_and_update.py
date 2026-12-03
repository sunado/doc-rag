"""End-to-end tests for index, hash-based update (modify/add/delete), OCR tool calls, and CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from docx import Document
from openpyxl import Workbook
from PIL import Image
from typer.testing import CliRunner

from doc_rag.cli import app
from doc_rag.config import AppConfig
from doc_rag.indexer import DocumentIndexer
from doc_rag.kg import KnowledgeGraphStore
from doc_rag.llm.client import ChatResponse, ToolCall


class StubOCRService:
    def parse_image_to_markdown(
        self,
        image_path: str | Path,
        prefer_markdown_table: bool = True,
    ) -> dict[str, Any]:
        return {
            "image_path": str(image_path),
            "engine": "stub_paddleocr",
            "has_table": True,
            "markdown": "| Feature | Status |\n| --- | --- |\n| HybridSearch | Active |",
        }


class StubLLMClient:
    def __init__(self) -> None:
        self.ocr_tool_invocations = 0

    def close(self) -> None:
        pass

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ChatResponse:
        if tools:
            has_tool_reply = any(m.get("role") == "tool" for m in messages)
            if not has_tool_reply:
                self.ocr_tool_invocations += 1
                user_text = messages[-1]["content"]
                path_line = [ln for ln in user_text.splitlines() if ln.startswith("Image path:")][0]
                img_path = path_line.split("Image path:", 1)[1].strip()
                return ChatResponse(
                    content="",
                    tool_calls=[
                        ToolCall(
                            id=f"tc_{self.ocr_tool_invocations}",
                            name="ocr_parse_image",
                            arguments={"image_path": img_path, "prefer_markdown_table": True},
                        )
                    ],
                )
            return ChatResponse(
                content="| Feature | Status |\n| --- | --- |\n| HybridSearch | Active |",
                tool_calls=[],
            )
        return ChatResponse(content="Stub answer citing [1].", tool_calls=[])


def _create_sample_docs(folder: Path) -> tuple[Path, Path, Path]:
    folder.mkdir(parents=True, exist_ok=True)
    # 1. TXT
    txt_file = folder / "readme.txt"
    txt_file.write_text("Apollo Engine uses MiniCPM5 4-bit GGUF on llama.cpp.\n", encoding="utf-8")

    # 2. XLSX
    xlsx_file = folder / "budget.xlsx"
    wb = Workbook()
    ws = wb.active
    ws.title = "Budget2026"
    ws.append(["Team", "Allocation"])
    ws.append(["Platform", "$450,000"])
    wb.save(str(xlsx_file))

    # 3. DOCX with embedded image
    img_path = folder / "_tmp_embed.png"
    Image.new("RGB", (64, 64), color=(200, 220, 240)).save(img_path)
    docx_file = folder / "design.docx"
    doc = Document()
    doc.add_heading("Design Overview", level=1)
    doc.add_paragraph("See table image below for rollout status.")
    doc.add_picture(str(img_path))
    doc.save(str(docx_file))
    img_path.unlink()

    return txt_file, xlsx_file, docx_file


def test_index_and_hash_based_update_lifecycle(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    txt_file, xlsx_file, docx_file = _create_sample_docs(docs_dir)

    cfg = AppConfig()
    cfg.paths.temp_dir = tmp_path / ".temp"
    cfg.paths.db_path = tmp_path / ".doc_rag" / "kg.db"
    cfg.embedding.provider = "hash"
    cfg.embedding.dimension = 128
    cfg.indexing.extract_kg_with_llm = False
    cfg.ocr.use_llm_tool_calling = True

    stub_llm = StubLLMClient()
    with DocumentIndexer(
        config=cfg,
        llm_client=stub_llm,  # type: ignore[arg-type]
        ocr_service=StubOCRService(),  # type: ignore[arg-type]
    ) as indexer:
        # 1. Initial index
        summary1 = indexer.index_folder(docs_dir)
        assert summary1.total_discovered == 3
        assert summary1.indexed == 3
        assert summary1.failed == []
        assert summary1.ocr_tool_calls == 1
        assert stub_llm.ocr_tool_invocations == 1

        # 2. Update with no changes -> all skipped via SHA-256 hash
        summary2 = indexer.update_folder(docs_dir)
        assert summary2.skipped == 3
        assert summary2.updated == 0
        assert summary2.indexed == 0
        assert summary2.deleted == 0

        # 3. Modify 1 file, add 1 file, delete 1 file
        txt_file.write_text("Apollo Engine upgraded to CUDA mode with MiniCPM5.\n", encoding="utf-8")
        new_md = docs_dir / "changelog.md"
        new_md.write_text("# Changelog\n\nAdded MCP server endpoint.\n", encoding="utf-8")
        xlsx_file.unlink()

        summary3 = indexer.update_folder(docs_dir)
        assert summary3.updated == 1
        assert summary3.indexed == 1
        assert summary3.skipped == 1
        assert summary3.deleted == 1

    with KnowledgeGraphStore(cfg.paths.db_path, embedding_dim=128) as store:
        docs = store.list_documents()
        names = {d["file_name"] for d in docs}
        assert names == {"readme.txt", "design.docx", "changelog.md"}


def test_cli_end_to_end_index_update_search_status_doctor(tmp_path: Path) -> None:
    docs_dir = tmp_path / "folder"
    docs_dir.mkdir()
    (docs_dir / "guide.md").write_text(
        "# Deployment Guide\n\nLine two explains sqlite-vec indexing.\nLine three explains CUDA acceleration.\n",
        encoding="utf-8",
    )

    cfg_path = tmp_path / "doc_rag.toml"
    db_path = tmp_path / "kg.db"
    temp_dir = tmp_path / ".temp"
    cfg_path.write_text(
        f"""
[paths]
temp_dir = "{temp_dir.as_posix()}"
db_path = "{db_path.as_posix()}"

[embedding]
provider = "hash"
dimension = 128

[indexing]
extract_kg_with_llm = false

[ocr]
enabled = false
""",
        encoding="utf-8",
    )

    runner = CliRunner()

    res_doc = runner.invoke(app, ["doctor", "--config", str(cfg_path)])
    assert res_doc.exit_code == 0
    assert "sqlite-vec" in res_doc.stdout

    res_idx = runner.invoke(app, ["index", str(docs_dir), "--config", str(cfg_path)])
    assert res_idx.exit_code == 0
    assert "Index Complete" in res_idx.stdout

    res_upd = runner.invoke(app, ["update", str(docs_dir), "--config", str(cfg_path)])
    assert res_upd.exit_code == 0
    assert "Knowledge Graph Update Complete" in res_upd.stdout

    res_search = runner.invoke(
        app,
        ["hybrid-search", "sqlite-vec indexing", "--config", str(cfg_path), "--no-llm", "--json"],
    )
    assert res_search.exit_code == 0
    payload = json.loads(res_search.stdout)
    assert payload["sources"]
    top = payload["sources"][0]
    assert top["file_name"] == "guide.md"
    assert top["position"]["start_line"] >= 1
    assert "Lines" in top["position"]["label"]

    res_status = runner.invoke(app, ["status", "--config", str(cfg_path)])
    assert res_status.exit_code == 0
    assert "guide.md" in res_status.stdout


def test_default_port_9992_and_sibling_temp_and_data_layout(tmp_path: Path, monkeypatch) -> None:
    cfg = AppConfig()
    assert cfg.llm.base_url == "http://127.0.0.1:9992/v1"
    assert cfg.llm.enable_thinking is False
    assert cfg.embedding.provider == "sentence-transformers"
    assert cfg.embedding.sentence_transformers_model == "microsoft/harrier-oss-v1-270m"
    assert cfg.embedding.dimension == 640
    assert cfg.indexing.chunk_size == 1500
    assert cfg.indexing.chunk_overlap == 200
    assert cfg.indexing.extract_kg_with_llm is False
    assert cfg.search.vector_weight == 0.67
    assert cfg.search.fts_weight == 0.33
    assert cfg.search.graph_weight == 0.0

    parent_dir = tmp_path / "workspace"
    target_dir = parent_dir / "my_docs"
    target_dir.mkdir(parents=True)
    doc_file = target_dir / "handbook.md"
    doc_file.write_text("# Handbook\n\nDefault llama-server runs on port 9992.\n", encoding="utf-8")

    # Use local hash embedding via env var so test runs offline without touching sibling layout
    monkeypatch.setenv("DOC_RAG_EMBEDDING_PROVIDER", "hash")
    monkeypatch.chdir(tmp_path)

    runner = CliRunner()
    res_idx = runner.invoke(app, ["index", str(target_dir), "--no-ocr", "--no-llm-kg"])
    assert res_idx.exit_code == 0, res_idx.stdout

    sibling_temp = parent_dir / ".temp" / "my_docs"
    sibling_data = parent_dir / ".data" / "my_docs"
    assert sibling_temp.is_dir()
    assert (sibling_temp / "markdown").is_dir()
    assert sibling_data.is_dir()
    assert (sibling_data / "knowledge_graph.db").is_file()
    assert (sibling_data / "hashes.json").is_file()
    assert (sibling_data / "README.md").is_file()
    assert (sibling_data / "LICENSE").is_file()

    hashes = json.loads((sibling_data / "hashes.json").read_text(encoding="utf-8"))
    assert hashes["total_files"] == 1
    assert str(doc_file.resolve()) in hashes["files"]
    assert len(hashes["files"][str(doc_file.resolve())]["sha256"]) == 64

    # Indexing a second sibling folder under the same parent must not conflict
    second_dir = parent_dir / "other_docs"
    second_dir.mkdir(parents=True)
    (second_dir / "notes.md").write_text("# Notes\n\nSecond folder isolated index.\n", encoding="utf-8")
    res_idx2 = runner.invoke(app, ["index", str(second_dir), "--no-ocr", "--no-llm-kg"])
    assert res_idx2.exit_code == 0, res_idx2.stdout
    assert (parent_dir / ".temp" / "other_docs" / "markdown").is_dir()
    assert (parent_dir / ".data" / "other_docs" / "knowledge_graph.db").is_file()
    # Original index remains intact
    assert (sibling_data / "knowledge_graph.db").is_file()

    # Search using --target resolves sibling .data/<target_name>/knowledge_graph.db automatically
    res_search = runner.invoke(
        app,
        ["search", "port 9992", "--target", str(target_dir), "--no-llm", "--json"],
    )
    assert res_search.exit_code == 0, res_search.stdout
    payload = json.loads(res_search.stdout)
    assert payload["sources"]
    assert payload["sources"][0]["file_name"] == "handbook.md"

    res_search2 = runner.invoke(
        app,
        ["search", "isolated index", "--target", str(second_dir), "--no-llm", "--json"],
    )
    assert res_search2.exit_code == 0, res_search2.stdout
    payload2 = json.loads(res_search2.stdout)
    assert payload2["sources"]
    assert payload2["sources"][0]["file_name"] == "notes.md"


def test_llama_server_nomic_v2_prefixes_and_overflow_truncation() -> None:
    import httpx

    from doc_rag.config import EmbeddingConfig
    from doc_rag.llm.client import EmbeddingClient

    seen_inputs: list[list[str]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        inputs = list(body["input"])
        seen_inputs.append(inputs)
        # Simulate nomic-embed-text-v2-moe 512-token slot rejection for oversized inputs
        if any(len(item) > 400 for item in inputs):
            return httpx.Response(
                400,
                json={"error": {"message": "input is too large to process. increase the physical batch size"}},
            )
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": idx, "embedding": [1.0, 0.0, 0.0, 0.0]}
                    for idx in range(len(inputs))
                ]
            },
        )

    cfg = EmbeddingConfig(
        provider="llama-server",
        model="nomic-embed-text-v2-moe",
        dimension=4,
        fallback_to_fastembed=False,
        fallback_to_hash=False,
    )
    with EmbeddingClient(cfg) as client:
        client._http = httpx.Client(transport=httpx.MockTransport(_handler))

        q_vec = client.embed_query("日本語とEnglishの検索")
        assert len(q_vec) == 4
        assert seen_inputs[-1] == ["search_query: 日本語とEnglishの検索"]

        # One normal passage + one oversized passage that triggers per-item truncation retry
        long_jp = "日本語テスト" * 120
        vecs = client.embed_passages(["short chunk", long_jp])
        assert len(vecs) == 2
        assert client.active_provider == "llama-server"
        assert client.active_model == "nomic-embed-text-v2-moe"
        # First attempt sent both with search_document: prefix
        assert seen_inputs[1][0] == "search_document: short chunk"
        assert seen_inputs[1][1].startswith("search_document: ")
        # Final retry truncated the long item to <= 400 chars and succeeded
        assert len(seen_inputs[-1]) == 1
        assert len(seen_inputs[-1][0]) <= 400


