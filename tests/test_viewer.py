"""Tests for doc-rag Lens web viewer, GraphDataService, REST API, and `doc_rag view` CLI."""

from __future__ import annotations

from pathlib import Path

import pytest
from starlette.testclient import TestClient
from typer.testing import CliRunner

from doc_rag.cli import app as cli_app
from doc_rag.cli import resolve_view_db_path
from doc_rag.config import AppConfig
from doc_rag.indexer import DocumentIndexer
from doc_rag.viewer import GraphDataService, create_viewer_app


def _build_sample_workspace(tmp_path: Path) -> tuple[Path, Path, Path, AppConfig]:
    """Create a small indexed multi-document workspace with shared KG entities."""
    docs_dir = tmp_path / "docs"
    sub_dir = docs_dir / "security"
    sub_dir.mkdir(parents=True)

    doc1 = docs_dir / "architecture.md"
    doc1.write_text(
        "# Platform Architecture\n\n"
        "AcmeCloud uses `sqlite-vec` and MiniCPM5 for local Knowledge Graph retrieval.\n\n"
        "## Components\n\n"
        "The Indexing Pipeline feeds KnowledgeGraphStore and connects to RapidOCR.\n",
        encoding="utf-8",
    )

    doc2 = sub_dir / "roadmap.md"
    doc2.write_text(
        "# Security Roadmap\n\n"
        "AcmeCloud integrates `sqlite-vec` with ZeroTrust Gateway for local privacy.\n\n"
        "## Metrics\n\n"
        "MiniCPM5 targets sub-second query latency on local CPU hardware.\n",
        encoding="utf-8",
    )

    cfg = AppConfig()
    cfg.apply_target_sibling_layout(docs_dir)
    cfg.embedding.provider = "hash"
    cfg.embedding.dimension = 64
    cfg.ocr.enabled = False
    cfg.indexing.extract_kg_with_llm = False

    with DocumentIndexer(cfg) as indexer:
        summary = indexer.index_folder(docs_dir)
        assert summary.indexed == 2
        assert summary.total_entities > 0

    return docs_dir, cfg.paths.data_dir, cfg.paths.db_path, cfg


def test_graph_service_and_file_content_fallbacks(tmp_path: Path) -> None:
    docs_dir, _data_dir, db_path, cfg = _build_sample_workspace(tmp_path)
    svc = GraphDataService(db_path=db_path, config=cfg)

    meta = svc.get_meta()
    assert meta["counts"]["documents"] == 2
    assert meta["counts"]["chunks"] >= 2
    assert meta["counts"]["entities"] > 0
    assert meta["embedding_dim"] == 64

    graph = svc.get_graph(include_docs=True)
    doc_nodes = [n for n in graph["nodes"] if n["kind"] == "document"]
    ent_nodes = [n for n in graph["nodes"] if n["kind"] == "entity"]
    assert len(doc_nodes) == 2
    assert len(ent_nodes) > 0
    assert len(graph["communities"]) >= 1

    # Check shared entity across both docs (`sqlite-vec` appears in both markdown files)
    shared = next((n for n in ent_nodes if n["doc_count"] >= 2), None)
    assert shared is not None
    assert shared["doc_count"] == 2

    detail = svc.get_entity_detail(shared["entity_id"])
    assert detail is not None
    assert detail["metrics"]["doc_count"] == 2
    assert len(detail["occurrences"]) >= 2
    assert all(o["start_line"] >= 1 for o in detail["occurrences"])

    exp = svc.expand_entity(shared["entity_id"], hops=2, direction="both")
    assert exp["seed"] == f"e:{shared['entity_id']}"
    assert f"e:{shared['entity_id']}" in exp["node_ids"]

    arch = svc.get_architecture()
    assert len(arch["hotspots"]) > 0
    assert len(arch["doc_bridges"]) >= 1
    assert arch["doc_bridges"][0]["shared_count"] >= 1

    # File content reader: 1) temp_md mode
    docs = svc.list_documents()
    doc_id = docs[0]["id"]
    content_temp = svc.get_document_content(doc_id)
    assert content_temp is not None
    assert content_temp["content_source"] == "temp_md"
    assert content_temp["line_map_exact"] is True
    assert len(content_temp["chunks"]) >= 1
    assert len(content_temp["entities"]) >= 1

    # 2) source_file fallback when .temp markdown is deleted
    temp_md = Path(content_temp["document"]["temp_md_path"])
    if temp_md.exists():
        temp_md.unlink()
    content_src = svc.get_document_content(doc_id)
    assert content_src is not None
    assert content_src["content_source"] == "source_file"
    assert len(content_src["content"]) > 0

    # 3) chunks_reconstructed fallback when both .temp and original file are gone
    orig_file = Path(content_src["document"]["file_path"])
    orig_file.unlink()
    content_rebuilt = svc.get_document_content(doc_id)
    assert content_rebuilt is not None
    assert content_rebuilt["content_source"] == "chunks_reconstructed"
    assert len(content_rebuilt["content"]) > 0


def test_viewer_http_api_and_static_ui(tmp_path: Path) -> None:
    _docs_dir, _data_dir, db_path, cfg = _build_sample_workspace(tmp_path)
    web_app = create_viewer_app(db_path=db_path, config=cfg)

    with TestClient(web_app) as client:
        # Static SPA + assets
        r_index = client.get("/")
        assert r_index.status_code == 200
        assert "doc-rag" in r_index.text
        assert "/static/lens.js" in r_index.text

        assert client.get("/static/lens.css").status_code == 200
        assert client.get("/static/lens.js").status_code == 200

        # Meta & Graph
        r_meta = client.get("/api/meta")
        assert r_meta.status_code == 200
        assert r_meta.json()["counts"]["documents"] == 2

        r_graph = client.get("/api/graph?include_docs=true")
        assert r_graph.status_code == 200
        g = r_graph.json()
        assert len(g["nodes"]) >= 4

        ent_node = next(n for n in g["nodes"] if n["kind"] == "entity")
        doc_node = next(n for n in g["nodes"] if n["kind"] == "document")

        # Entity detail & expand
        r_ent = client.get(f"/api/entities/{ent_node['entity_id']}")
        assert r_ent.status_code == 200
        ent_detail = r_ent.json()
        assert ent_detail["name"] == ent_node["label"]
        assert len(ent_detail["occurrences"]) >= 1

        r_exp = client.get(f"/api/entities/{ent_node['entity_id']}/expand?hops=1&direction=both")
        assert r_exp.status_code == 200
        assert ent_node["id"] in r_exp.json()["node_ids"]

        # Documents list, content, raw file
        r_docs = client.get("/api/documents")
        assert r_docs.status_code == 200
        assert r_docs.json()["count"] == 2

        r_content = client.get(f"/api/documents/{doc_node['doc_id']}/content")
        assert r_content.status_code == 200
        doc_payload = r_content.json()
        assert "AcmeCloud" in doc_payload["content"]
        first_chunk_id = doc_payload["chunks"][0]["chunk_id"]

        r_raw = client.get(f"/api/documents/{doc_node['doc_id']}/raw")
        assert r_raw.status_code == 200
        assert "AcmeCloud" in r_raw.text

        # Original endpoint loads original file without converted loc markers
        r_orig = client.get(f"/api/documents/{doc_node['doc_id']}/original")
        assert r_orig.status_code == 200
        orig_payload = r_orig.json()
        assert orig_payload["original"]["viewer_type"] == "text"
        assert "AcmeCloud" in orig_payload["original"]["text"]
        assert "doc_rag:loc" not in orig_payload["original"]["text"]

        # Metadata-only content fetch (used by Galaxy document inspector)
        r_meta_only = client.get(f"/api/documents/{doc_node['doc_id']}/content?include_content=false")
        assert r_meta_only.status_code == 200
        assert r_meta_only.json()["content_source"] == "metadata_only"
        assert r_meta_only.json()["content"] == ""

        # Chunk detail
        r_chunk = client.get(f"/api/chunks/{first_chunk_id}")
        assert r_chunk.status_code == 200
        assert r_chunk.json()["chunk_id"] == first_chunk_id

        # Architecture
        r_arch = client.get("/api/architecture")
        assert r_arch.status_code == 200
        assert len(r_arch.json()["doc_bridges"]) >= 1

        # Search (lexical and hybrid)
        r_lex = client.get("/api/search?q=MiniCPM5&mode=lexical")
        assert r_lex.status_code == 200
        assert len(r_lex.json()["hits"]) >= 1

        r_hyb = client.get("/api/search?q=sqlite-vec&mode=hybrid&synthesize=false")
        assert r_hyb.status_code == 200
        assert len(r_hyb.json()["hits"]) >= 1

        # 404 checks
        assert client.get("/api/entities/999999").status_code == 404
        assert client.get("/api/documents/999999/original").status_code == 404
        assert client.get("/api/documents/999999/content").status_code == 404
        assert client.get("/api/documents/999999/raw").status_code == 404
        assert client.get("/api/chunks/999999").status_code == 404


def test_original_file_viewer_multiformat(tmp_path: Path) -> None:
    """Verify Lens `/api/documents/{id}/original` renders PDF, XLSX, DOCX, PPTX, MD directly without `.temp` MD."""
    import pymupdf
    from docx import Document as DocxDoc
    from openpyxl import Workbook
    from pptx import Presentation

    docs_dir = tmp_path / "multi_docs"
    docs_dir.mkdir(parents=True)

    # 1. PDF (2 pages)
    pdf_path = docs_dir / "report_日本語.pdf"
    pdf = pymupdf.open()
    p1 = pdf.new_page()
    p1.insert_text((72, 72), "Page One: AcmeCloud PDF Architecture Overview")
    p2 = pdf.new_page()
    p2.insert_text((72, 72), "Page Two: ZeroTrust Gateway Metrics")
    pdf.save(str(pdf_path))
    pdf.close()

    # 2. XLSX with 2 sheets & merged cells
    xlsx_path = docs_dir / "budget.xlsx"
    wb = Workbook()
    ws1 = wb.active
    ws1.title = "Summary"
    ws1["A1"] = "Quarter"
    ws1["B1"] = "Revenue"
    ws1["A2"] = "Q1"
    ws1["B2"] = 125000
    ws1.merge_cells("A3:B3")
    ws1["A3"] = "Merged Footer Note"
    ws2 = wb.create_sheet("Details")
    ws2["A1"] = "Item"
    ws2["A2"] = "AcmeCloud License"
    wb.save(str(xlsx_path))
    wb.close()

    # 3. DOCX with heading, formatted run, and table
    docx_path = docs_dir / "design.docx"
    ddoc = DocxDoc()
    ddoc.add_heading("System Design", level=1)
    para = ddoc.add_paragraph()
    run = para.add_run("AcmeCloud Core")
    run.bold = True
    tbl = ddoc.add_table(rows=2, cols=2)
    tbl.cell(0, 0).text = "Component"
    tbl.cell(0, 1).text = "Owner"
    tbl.cell(1, 0).text = "Lens Viewer"
    tbl.cell(1, 1).text = "Platform Team"
    ddoc.save(str(docx_path))

    # 4. PPTX with slide title, bullet, and speaker notes
    pptx_path = docs_dir / "deck.pptx"
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "Quarterly Review"
    tf = slide.placeholders[1].text_frame
    tf.text = "AcmeCloud adoption increased 40%"
    slide.notes_slide.notes_text_frame.text = "Remind audience about Q4 roadmap"
    prs.save(str(pptx_path))

    # 5. Markdown file
    md_path = docs_dir / "notes.md"
    md_path.write_text("# Original Notes\n\nDirect markdown content without loc markers.\n", encoding="utf-8")

    cfg = AppConfig()
    cfg.apply_target_sibling_layout(docs_dir)
    cfg.embedding.provider = "hash"
    cfg.embedding.dimension = 64
    cfg.ocr.enabled = False
    cfg.indexing.extract_kg_with_llm = False

    with DocumentIndexer(cfg) as indexer:
        summary = indexer.index_folder(docs_dir)
        assert summary.indexed == 5

    # Delete ALL .temp markdown files to prove original viewer never relies on converted MD
    for md_file in (cfg.paths.temp_dir / "markdown").glob("*.md"):
        md_file.unlink()

    web_app = create_viewer_app(db_path=cfg.paths.db_path, config=cfg)
    with TestClient(web_app) as client:
        docs = client.get("/api/documents").json()["documents"]
        by_name = {d["file_name"]: d["id"] for d in docs}

        # PDF original + Unicode Content-Disposition check
        r_pdf = client.get(f"/api/documents/{by_name['report_日本語.pdf']}/original")
        assert r_pdf.status_code == 200
        pdf_orig = r_pdf.json()["original"]
        assert pdf_orig["viewer_type"] == "pdf"
        assert pdf_orig["page_count"] == 2
        assert pdf_orig["raw_url"].endswith("/raw")

        r_pdf_raw = client.get(pdf_orig["raw_url"])
        assert r_pdf_raw.status_code == 200
        assert r_pdf_raw.headers["content-type"] == "application/pdf"
        assert "inline" in r_pdf_raw.headers["content-disposition"]
        assert "filename*=UTF-8''" in r_pdf_raw.headers["content-disposition"]

        # XLSX original
        r_xlsx = client.get(f"/api/documents/{by_name['budget.xlsx']}/original")
        assert r_xlsx.status_code == 200
        xlsx_orig = r_xlsx.json()["original"]
        assert xlsx_orig["viewer_type"] == "spreadsheet"
        assert [s["name"] for s in xlsx_orig["sheets"]] == ["Summary", "Details"]
        assert xlsx_orig["sheets"][0]["col_headers"] == ["A", "B"]
        merged_row = xlsx_orig["sheets"][0]["rows"][2]["cells"]
        assert len(merged_row) == 1
        assert merged_row[0]["v"] == "Merged Footer Note"
        assert merged_row[0]["cs"] == 2

        # DOCX original
        r_docx = client.get(f"/api/documents/{by_name['design.docx']}/original")
        assert r_docx.status_code == 200
        docx_orig = r_docx.json()["original"]
        assert docx_orig["viewer_type"] == "docx"
        types = [b["type"] for b in docx_orig["blocks"]]
        assert "heading" in types and "paragraph" in types and "table" in types
        para_block = next(b for b in docx_orig["blocks"] if b["type"] == "paragraph")
        assert para_block["runs"][0]["b"] is True

        # PPTX original
        r_pptx = client.get(f"/api/documents/{by_name['deck.pptx']}/original")
        assert r_pptx.status_code == 200
        pptx_orig = r_pptx.json()["original"]
        assert pptx_orig["viewer_type"] == "slides"
        assert pptx_orig["slide_count"] == 1
        assert pptx_orig["slides"][0]["title"] == "Quarterly Review"
        assert "Q4 roadmap" in pptx_orig["slides"][0]["notes"]

        # Original Markdown (no doc_rag:loc marker!)
        r_md = client.get(f"/api/documents/{by_name['notes.md']}/original")
        assert r_md.status_code == 200
        md_orig = r_md.json()["original"]
        assert md_orig["viewer_type"] == "text"
        assert md_orig["is_markdown"] is True
        assert md_orig["text"].startswith("# Original Notes")
        assert "doc_rag:loc" not in md_orig["text"]

        # Missing original file on disk
        md_path.unlink()
        r_missing = client.get(f"/api/documents/{by_name['notes.md']}/original")
        assert r_missing.status_code == 200
        assert r_missing.json()["original"]["viewer_type"] == "missing"


def test_cli_view_path_resolution_and_missing_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    docs_dir, data_dir, db_path, _cfg = _build_sample_workspace(tmp_path)

    # 1. Direct DB file path
    _, resolved = resolve_view_db_path(path=db_path)
    assert resolved == db_path

    # 2. `.data` directory path
    _, resolved = resolve_view_db_path(path=data_dir)
    assert resolved == db_path

    # 3. Parent directory containing `.data/knowledge_graph.db`
    _, resolved = resolve_view_db_path(path=tmp_path)
    assert resolved == db_path

    # 4. Target document folder (sibling `.data/knowledge_graph.db`)
    _, resolved = resolve_view_db_path(path=docs_dir)
    assert resolved == db_path

    # 5. No arguments from parent directory containing `.data/`
    monkeypatch.chdir(tmp_path)
    _, resolved = resolve_view_db_path()
    assert resolved == db_path

    # 6. No arguments from inside `.data/` directory
    monkeypatch.chdir(data_dir)
    _, resolved = resolve_view_db_path()
    assert resolved == db_path

    # CLI help & missing DB exit behavior
    runner = CliRunner()
    res_help = runner.invoke(cli_app, ["view", "--help"])
    assert res_help.exit_code == 0
    assert "Lens" in res_help.output

    missing = tmp_path / "does_not_exist.db"
    res_missing = runner.invoke(cli_app, ["view", str(missing), "--no-open"])
    assert res_missing.exit_code == 1
    assert "not found" in res_missing.output.lower()
