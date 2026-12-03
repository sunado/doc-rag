"""Typer + Rich CLI for doc-rag (Windows & Linux)."""

from __future__ import annotations

import json
import platform
import shutil
import sqlite3
from pathlib import Path
from typing import Literal, Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from doc_rag import __version__
from doc_rag.config import AppConfig, load_config
from doc_rag.converters import convert_single_document, discover_documents
from doc_rag.estimator import (
    IndexCheckEstimate,
    estimate_index_time,
    format_bytes,
    format_duration,
)
from doc_rag.indexer import DocumentIndexer
from doc_rag.kg import KnowledgeGraphLinker, KnowledgeGraphStore
from doc_rag.llm import EmbeddingClient, ImageOCRAgent, LLMClient
from doc_rag.mcp_server import run_mcp_server
from doc_rag.ocr import PaddleOCRService
from doc_rag.search import HybridSearchEngine, extract_query_snippet
from doc_rag.viewer import GraphDataService, run_viewer_server

app = typer.Typer(
    name="doc-rag",
    help="Cross-platform Knowledge Graph RAG CLI (llama.cpp MiniCPM5 + PaddleOCR tool calls + sqlite-vec + MCP).",
    no_args_is_help=True,
)
console = Console()


def _load_cfg(
    config_file: Optional[Path],
    target_folder: Optional[Path] = None,
    data_dir: Optional[Path] = None,
    db_path: Optional[Path] = None,
    temp_dir: Optional[Path] = None,
    device: Optional[str] = None,
) -> AppConfig:
    cfg = load_config(config_path=config_file)

    # When operating on a target folder, place `.temp` and `.data` at the same level
    # (sibling) as `target_folder`, unless explicitly overridden via CLI flags or absolute config paths.
    if target_folder is not None:
        use_sibling = config_file is None
        if not use_sibling:
            # If user passed a config file that left default relative paths (or omitted [paths]),
            # still follow sibling layout unless custom absolute paths were specified in config.
            raw_text = config_file.read_text(encoding="utf-8") if config_file.exists() else ""
            has_custom_paths = "[paths]" in raw_text
            use_sibling = not has_custom_paths

        if use_sibling:
            cfg.apply_target_sibling_layout(
                target_folder=target_folder,
                temp_dir_override=temp_dir,
                data_dir_override=data_dir,
                db_path_override=db_path,
            )
        else:
            if temp_dir is not None:
                cfg.paths.temp_dir = temp_dir.expanduser().resolve()
            if data_dir is not None:
                cfg.paths.data_dir = data_dir.expanduser().resolve()
                cfg.paths.db_path = (cfg.paths.data_dir / "knowledge_graph.db").resolve()
                cfg.paths.hash_file = (cfg.paths.data_dir / "hashes.json").resolve()
            if db_path is not None:
                cfg.paths.db_path = db_path.expanduser().resolve()
                cfg.paths.data_dir = cfg.paths.db_path.parent
                cfg.paths.hash_file = (cfg.paths.data_dir / "hashes.json").resolve()
    else:
        if temp_dir is not None:
            cfg.paths.temp_dir = temp_dir.expanduser().resolve()
        if data_dir is not None:
            cfg.paths.data_dir = data_dir.expanduser().resolve()
            cfg.paths.db_path = (cfg.paths.data_dir / "knowledge_graph.db").resolve()
            cfg.paths.hash_file = (cfg.paths.data_dir / "hashes.json").resolve()
        if db_path is not None:
            cfg.paths.db_path = db_path.expanduser().resolve()
            cfg.paths.data_dir = cfg.paths.db_path.parent
            cfg.paths.hash_file = (cfg.paths.data_dir / "hashes.json").resolve()

    if device is not None:
        dev = device.strip().lower()
        if dev not in ("cpu", "cuda"):
            raise typer.BadParameter("device must be 'cpu' or 'cuda'")
        cfg.llm.device = dev  # type: ignore[assignment]
        cfg.llm.n_gpu_layers = 99 if dev == "cuda" else 0
        cfg.ocr.device = dev  # type: ignore[assignment]
    return cfg


def _print_summary(title: str, summary: object) -> None:
    from doc_rag.models import IndexSummary

    assert isinstance(summary, IndexSummary)
    table = Table(title=title, show_header=False)
    table.add_column("Metric", style="bold cyan")
    table.add_column("Value")
    table.add_row("Folder", summary.folder)
    table.add_row("Discovered files", str(summary.total_discovered))
    table.add_row("Newly indexed", str(summary.indexed))
    table.add_row("Updated (hash changed)", str(summary.updated))
    table.add_row("Skipped (unchanged)", str(summary.skipped))
    table.add_row("Deleted (pruned)", str(summary.deleted))
    table.add_row("Chunks written", str(summary.total_chunks))
    table.add_row("Entities extracted", str(summary.total_entities))
    table.add_row("Relations extracted", str(summary.total_relations))
    table.add_row("OCR via LLM tool calls", str(summary.ocr_tool_calls))
    table.add_row("OCR fallbacks", str(summary.ocr_fallbacks))
    table.add_row("Failures", str(len(summary.failed)))
    console.print(table)
    for fail in summary.failed:
        console.print(f"[red]FAILED[/red] {fail['file']}: {fail['error']}")


@app.command("index")
def cmd_index(
    folder: Path = typer.Argument(..., help="Folder (or file) containing doc/docx/pdf/xlsx/xls/ppt/pptx/txt/md files."),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to doc_rag.toml."),
    data_dir: Optional[Path] = typer.Option(None, "--data-dir", help="Override sibling .data output directory."),
    db: Optional[Path] = typer.Option(None, "--db", help="Override SQLite sqlite-vec DB path."),
    temp_dir: Optional[Path] = typer.Option(None, "--temp-dir", help="Override sibling .temp markdown folder."),
    device: Optional[str] = typer.Option(None, "--device", help="Override device: cpu or cuda."),
    force: bool = typer.Option(False, "--force", "-f", help="Force re-converting and re-indexing all files."),
    no_ocr: bool = typer.Option(False, "--no-ocr", help="Skip PaddleOCR image parsing."),
    llm_kg: Optional[bool] = typer.Option(
        None,
        "--llm-kg/--no-llm-kg",
        help="Enable/disable LLM-based KG extraction (default: off, fast local heuristic KG).",
    ),
    kg_workers: Optional[int] = typer.Option(
        None,
        "--kg-workers",
        help="Parallel LLM workers for KG extraction (default: auto, 4 on cuda / 1 on cpu).",
    ),
) -> None:
    """Index a document folder: creates sibling `.temp` & `.data` (SQLite DB, hashes.json, README, LICENSE)."""
    cfg = _load_cfg(config, target_folder=folder, data_dir=data_dir, db_path=db, temp_dir=temp_dir, device=device)
    if no_ocr:
        cfg.ocr.enabled = False
    if llm_kg is not None:
        cfg.indexing.extract_kg_with_llm = llm_kg
    if kg_workers is not None:
        cfg.indexing.kg_concurrency = max(1, kg_workers)

    with DocumentIndexer(cfg) as indexer:
        summary = indexer.index_folder(
            folder=folder,
            force=force,
            on_progress=lambda msg: console.print(f"[dim]>[/dim] {msg}"),
        )
    _print_summary("Index Complete", summary)
    console.print(f"[dim]Temp markdown:[/dim] {cfg.paths.temp_dir}")
    console.print(f"[dim]Data output:  [/dim] {cfg.paths.data_dir}")


def _print_check_estimate(estimate: IndexCheckEstimate, show_all_files: bool = False) -> None:
    rt = estimate.runtime
    if estimate.files_to_process == 0:
        est_headline = "[bold green]0s[/bold green] (nothing new or modified to index)"
    else:
        est_headline = (
            f"[bold yellow]{format_duration(estimate.estimated_seconds)}[/bold yellow] "
            f"[dim](range: {format_duration(estimate.estimated_low_seconds)} – "
            f"{format_duration(estimate.estimated_high_seconds)})[/dim]"
        )

    if rt.probed_llm:
        llm_mode = (
            f"ONLINE (probed ~{rt.gen_tokens_per_sec:.0f} gen tok/s, "
            f"~{rt.prompt_tokens_per_sec:.0f} prompt tok/s)"
        )
    elif rt.llm_online:
        llm_mode = f"ONLINE ({rt.llm_device.upper()} baseline)"
    elif not rt.probe_attempted:
        llm_mode = f"NOT PROBED ({rt.llm_device.upper()} baseline)"
    else:
        llm_mode = f"OFFLINE ({rt.llm_device.upper()} baseline)"

    summary_tbl = Table(title="Index Processing Time Estimate", show_header=False)
    summary_tbl.add_column("Metric", style="bold cyan")
    summary_tbl.add_column("Value")
    summary_tbl.add_row("Folder", estimate.folder)
    summary_tbl.add_row(
        "Files discovered",
        f"{estimate.total_discovered} ({format_bytes(estimate.total_size_bytes)})",
    )
    summary_tbl.add_row(
        "Files to process",
        (
            f"{estimate.files_to_process} "
            f"[dim](new={estimate.new_files}, modified={estimate.modified_files}"
            + (f", force={estimate.force_reindex_files}" if estimate.force_reindex_files else "")
            + f", skipped={estimate.unchanged_files}"
            + (f", errors={estimate.error_files}" if estimate.error_files else "")
            + f"; {format_bytes(estimate.process_size_bytes)})[/dim]"
        ),
    )
    summary_tbl.add_row(
        "Estimated workload",
        (
            f"{estimate.total_pages_or_sheets} pages/sheets, "
            f"~{estimate.total_estimated_chunks} chunks, "
            f"{estimate.total_ocr_images} OCR image(s)"
        ),
    )
    summary_tbl.add_row(
        "Pipeline config",
        (
            f"device={rt.llm_device}, "
            f"kg={'LLM' if estimate.llm_kg_enabled else 'heuristic'}, "
            f"ocr={'on' if estimate.ocr_enabled else 'off'}"
            + (f" ({rt.ocr_engine}" + (", LLM tool-call)" if estimate.ocr_llm_tool_calling else ")") if estimate.ocr_enabled else "")
            + f", embeddings={rt.embedding_provider_effective}"
        ),
    )
    summary_tbl.add_row("LLM backend", llm_mode)
    summary_tbl.add_row("Estimated time", est_headline)
    summary_tbl.add_row("Check completed in", f"{estimate.inspection_elapsed_seconds:.2f}s (read-only)")
    console.print(summary_tbl)

    if estimate.files_to_process > 0:
        total = max(estimate.estimated_seconds, 1e-6)
        ocr_total = estimate.ocr_init_seconds + estimate.ocr_seconds
        emb_total = estimate.embedding_init_seconds + estimate.embedding_seconds

        stage_tbl = Table(title="Estimated Time Breakdown by Stage")
        stage_tbl.add_column("Stage", style="bold cyan")
        stage_tbl.add_column("Workload")
        stage_tbl.add_column("Est. Time", justify="right")
        stage_tbl.add_column("Share", justify="right")

        stages = [
            (
                "Document conversion",
                f"{estimate.files_to_process} files, {estimate.total_pages_or_sheets} pages/sheets",
                estimate.conversion_seconds,
            ),
            (
                f"OCR ({rt.ocr_engine})" + (" + LLM tool calls" if estimate.ocr_llm_tool_calling else ""),
                (
                    f"{estimate.total_ocr_images} image(s)"
                    + (f" (+{format_duration(estimate.ocr_init_seconds)} init)" if estimate.ocr_init_seconds else "")
                    if estimate.ocr_enabled
                    else "disabled (--no-ocr)"
                ),
                ocr_total,
            ),
            (
                "KG extraction",
                f"~{estimate.total_estimated_chunks} chunks ({'LLM' if estimate.llm_kg_enabled else 'heuristic'})",
                estimate.kg_seconds,
            ),
            (
                "Embeddings",
                f"~{estimate.total_estimated_chunks * 3} texts ({rt.embedding_provider_effective})",
                emb_total,
            ),
            (
                "SQLite / sqlite-vec write",
                f"~{estimate.total_estimated_chunks} chunks",
                estimate.db_seconds,
            ),
        ]
        for stage_name, workload, sec in stages:
            pct = (sec / total) * 100.0
            stage_tbl.add_row(stage_name, workload, format_duration(sec), f"{pct:4.1f}%")
        stage_tbl.add_section()
        stage_tbl.add_row(
            "[bold]Total[/bold]",
            "",
            f"[bold yellow]{format_duration(estimate.estimated_seconds)}[/bold yellow]",
            "[bold]100.0%[/bold]",
        )
        console.print(stage_tbl)

    if estimate.files:
        ordered = sorted(
            estimate.files,
            key=lambda f: (0 if f.status != "unchanged" else 1, -f.total_seconds, f.file_name.lower()),
        )
        limit = len(ordered) if show_all_files else 25
        shown = ordered[:limit]

        file_tbl = Table(title="Per-File Breakdown")
        file_tbl.add_column("File", style="bold cyan", overflow="fold")
        file_tbl.add_column("Status")
        file_tbl.add_column("Details", overflow="fold")
        file_tbl.add_column("Chunks", justify="right")
        file_tbl.add_column("OCR Img", justify="right")
        file_tbl.add_column("Est. Time", justify="right")

        status_styles = {
            "new": "[green]new[/green]",
            "modified": "[yellow]modified[/yellow]",
            "force_reindex": "[yellow]force[/yellow]",
            "unchanged": "[dim]skipped[/dim]",
            "error": "[red]error[/red]",
        }
        for fe in shown:
            file_tbl.add_row(
                fe.file_name,
                status_styles.get(fe.status, fe.status),
                fe.error if fe.status == "error" else fe.detail,
                "-" if fe.status in ("unchanged", "error") else str(fe.estimated_chunks),
                "-" if fe.status in ("unchanged", "error") else str(fe.ocr_images),
                "0s" if fe.status in ("unchanged", "error") else format_duration(fe.total_seconds),
            )
        console.print(file_tbl)
        if len(ordered) > limit:
            console.print(
                f"[dim]Showing top {limit} of {len(ordered)} files (pass --all to list every file).[/dim]"
            )

    for note in rt.notes:
        console.print(f"[yellow]Note:[/yellow] {note}")

    tips: list[str] = []
    if estimate.estimated_seconds >= 60.0:
        if estimate.llm_kg_enabled and estimate.kg_seconds >= 30.0:
            tips.append(
                f"Pass [bold]--no-llm-kg[/bold] to use fast local heuristic KG extraction "
                f"(reduces estimate to ~{format_duration(estimate.estimate_without_llm_kg_seconds)})."
            )
        if estimate.ocr_enabled and (estimate.ocr_init_seconds + estimate.ocr_seconds) >= 30.0:
            tips.append(
                f"Pass [bold]--no-ocr[/bold] to skip OCR image/scanned-page parsing "
                f"(reduces estimate to ~{format_duration(estimate.estimate_without_ocr_seconds)})."
            )
        if rt.llm_device == "cpu" and rt.cuda_detected:
            tips.append("CUDA GPU detected — pass [bold]--device cuda[/bold] for much faster indexing.")

    if tips:
        console.print(Panel("\n".join(f"• {t}" for t in tips), title="Speedup Tips", border_style="blue"))


@app.command("check")
def cmd_check(
    folder: Path = typer.Argument(..., help="Folder (or file) to inspect and estimate indexing time for."),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to doc_rag.toml."),
    data_dir: Optional[Path] = typer.Option(None, "--data-dir", help="Override sibling .data directory (read-only)."),
    db: Optional[Path] = typer.Option(None, "--db", help="Override SQLite DB path (read-only)."),
    temp_dir: Optional[Path] = typer.Option(None, "--temp-dir", help="Override sibling .temp folder."),
    device: Optional[str] = typer.Option(None, "--device", help="Override device: cpu or cuda."),
    force: bool = typer.Option(False, "--force", "-f", help="Estimate as if re-indexing all files (--force)."),
    no_ocr: bool = typer.Option(False, "--no-ocr", help="Estimate without PaddleOCR image parsing."),
    llm_kg: Optional[bool] = typer.Option(
        None,
        "--llm-kg/--no-llm-kg",
        help="Estimate with/without LLM-based KG extraction (default: off, fast local heuristic KG).",
    ),
    kg_workers: Optional[int] = typer.Option(
        None,
        "--kg-workers",
        help="Override parallel KG LLM workers for estimation.",
    ),
    probe: bool = typer.Option(
        True,
        "--probe/--no-probe",
        help="Probe running llama-server for live throughput calibration (falls back to baseline if offline).",
    ),
    show_all: bool = typer.Option(False, "--all", help="Show every file in the per-file breakdown table."),
    as_json: bool = typer.Option(False, "--json", help="Emit structured JSON estimation report."),
) -> None:
    """Estimate `doc_rag index` processing time in read-only mode (no files or DB modified)."""
    cfg = _load_cfg(config, target_folder=folder, data_dir=data_dir, db_path=db, temp_dir=temp_dir, device=device)
    if no_ocr:
        cfg.ocr.enabled = False
    if llm_kg is not None:
        cfg.indexing.extract_kg_with_llm = llm_kg
    if kg_workers is not None:
        cfg.indexing.kg_concurrency = max(1, kg_workers)

    try:
        estimate = estimate_index_time(
            folder=folder,
            config=cfg,
            force=force,
            probe=probe,
            on_progress=None if as_json else (lambda msg: console.print(f"[dim]>[/dim] {msg}")),
        )
    except FileNotFoundError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    if as_json:
        console.print_json(json.dumps(estimate.to_dict(), ensure_ascii=False))
        return

    _print_check_estimate(estimate, show_all_files=show_all)


@app.command("update")
def cmd_update(
    folder: Path = typer.Argument(..., help="Document folder to check for file-hash changes."),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to doc_rag.toml."),
    data_dir: Optional[Path] = typer.Option(None, "--data-dir", help="Override sibling .data output directory."),
    db: Optional[Path] = typer.Option(None, "--db", help="Override SQLite sqlite-vec DB path."),
    temp_dir: Optional[Path] = typer.Option(None, "--temp-dir", help="Override sibling .temp markdown folder."),
    device: Optional[str] = typer.Option(None, "--device", help="Override device: cpu or cuda."),
    keep_deleted: bool = typer.Option(False, "--keep-deleted", help="Do not prune deleted files from KG."),
    no_ocr: bool = typer.Option(False, "--no-ocr", help="Skip PaddleOCR image parsing."),
    llm_kg: Optional[bool] = typer.Option(
        None,
        "--llm-kg/--no-llm-kg",
        help="Enable/disable LLM-based KG extraction (default: off, fast heuristic KG).",
    ),
    kg_workers: Optional[int] = typer.Option(
        None,
        "--kg-workers",
        help="Parallel LLM workers for KG extraction (default: auto, 4 on cuda / 1 on cpu).",
    ),
) -> None:
    """Update KG incrementally: check SHA-256 hashes -> re-convert & re-index changed files -> prune deleted."""
    cfg = _load_cfg(config, target_folder=folder, data_dir=data_dir, db_path=db, temp_dir=temp_dir, device=device)
    if no_ocr:
        cfg.ocr.enabled = False
    if llm_kg is not None:
        cfg.indexing.extract_kg_with_llm = llm_kg
    if kg_workers is not None:
        cfg.indexing.kg_concurrency = max(1, kg_workers)

    with DocumentIndexer(cfg) as indexer:
        summary = indexer.update_folder(
            folder=folder,
            prune_deleted=not keep_deleted,
            on_progress=lambda msg: console.print(f"[dim]>[/dim] {msg}"),
        )
    _print_summary("Knowledge Graph Update Complete", summary)
    console.print(f"[dim]Temp markdown:[/dim] {cfg.paths.temp_dir}")
    console.print(f"[dim]Data output:  [/dim] {cfg.paths.data_dir}")


def _print_link_summary(summary: object) -> None:
    from doc_rag.models import LinkSummary

    assert isinstance(summary, LinkSummary)
    table = Table(title="Stage-2 Knowledge Graph Link Complete", show_header=False)
    table.add_column("Metric", style="bold cyan")
    table.add_column("Value")
    table.add_row("Database", summary.db_path)
    table.add_row("Backend / Model", f"{summary.backend} ({summary.model}, device={summary.device})")
    table.add_row(
        "Documents",
        f"linked={summary.documents_linked}, skipped={summary.documents_skipped}, total={summary.documents_total}",
    )
    table.add_row("Chunks processed", str(summary.chunks_processed))
    table.add_row("Entities", f"{summary.entities_before} -> {summary.entities_after}")
    table.add_row("Relations", f"{summary.relations_before} -> {summary.relations_after}")
    if summary.relation_types:
        top_rels = ", ".join(f"{k}: {v}" for k, v in list(summary.relation_types.items())[:8])
        table.add_row("Top relation types", top_rels)
    table.add_row("Elapsed", format_duration(summary.elapsed_seconds))
    table.add_row("Failures", str(len(summary.failed)))
    console.print(table)
    for fail in summary.failed:
        console.print(f"[red]FAILED[/red] {fail['file']}: {fail['error']}")


@app.command("link")
def cmd_link(
    target: Optional[Path] = typer.Argument(
        None,
        help="Target folder/file whose sibling `.data/<name>/knowledge_graph.db` will be linked.",
    ),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to doc_rag.toml."),
    data_dir: Optional[Path] = typer.Option(None, "--data-dir", help="Override .data directory."),
    db: Optional[Path] = typer.Option(None, "--db", help="Override SQLite sqlite-vec DB path."),
    backend: Optional[str] = typer.Option(
        None,
        "--backend",
        "-b",
        help="KG linking backend: gliner2 (default), llm, or heuristic.",
    ),
    model: Optional[str] = typer.Option(
        None,
        "--model",
        "-m",
        help="GLiNER2 model ID/path (default: fastino/gliner2.5-multi-v1).",
    ),
    device: Optional[str] = typer.Option(
        None,
        "--device",
        help="Device for linking: auto, cpu, or cuda.",
    ),
    threshold: Optional[float] = typer.Option(
        None,
        "--threshold",
        help="Entity confidence threshold for GLiNER2 (default: 0.40).",
    ),
    relation_threshold: Optional[float] = typer.Option(
        None,
        "--relation-threshold",
        help="Relation confidence threshold for GLiNER2 (default: 0.40).",
    ),
    batch_size: Optional[int] = typer.Option(
        None,
        "--batch-size",
        help="Inference batch size for GLiNER2 (default: 8).",
    ),
    file_filter: str = typer.Option(
        "",
        "--file",
        help="Only link indexed documents whose name/path contains this substring.",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        "-f",
        help="Re-link documents even if already linked with the same model and thresholds.",
    ),
) -> None:
    """Stage-2 KG link: rebuild clean entities & semantic relations (GLiNER2/LLM) without re-indexing chunks."""
    # Only pass cpu/cuda to _load_cfg; allow `auto` directly on cfg.linking.device
    cfg_dev = device if (device and device.strip().lower() in ("cpu", "cuda")) else None
    cfg = _load_cfg(config, target_folder=target, data_dir=data_dir, db_path=db, device=cfg_dev)

    if backend is not None:
        b = backend.strip().lower()
        if b not in ("gliner2", "llm", "heuristic"):
            raise typer.BadParameter("backend must be 'gliner2', 'llm', or 'heuristic'")
        cfg.linking.backend = b  # type: ignore[assignment]
    if model is not None:
        cfg.linking.model = model.strip()
    if device is not None:
        d = device.strip().lower()
        if d not in ("auto", "cpu", "cuda"):
            raise typer.BadParameter("device must be 'auto', 'cpu', or 'cuda'")
        cfg.linking.device = d  # type: ignore[assignment]
    if threshold is not None:
        cfg.linking.threshold = max(0.05, min(0.99, float(threshold)))
    if relation_threshold is not None:
        cfg.linking.relation_threshold = max(0.05, min(0.99, float(relation_threshold)))
    if batch_size is not None:
        cfg.linking.batch_size = max(1, int(batch_size))

    try:
        with KnowledgeGraphLinker(cfg) as linker:
            summary = linker.link_database(
                force=force,
                file_filter=file_filter,
                on_progress=lambda msg: console.print(f"[dim]>[/dim] {msg}"),
            )
    except (FileNotFoundError, RuntimeError) as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_link_summary(summary)


def _run_search(
    query: str,
    config: Optional[Path],
    target: Optional[Path],
    data_dir: Optional[Path],
    db: Optional[Path],
    device: Optional[str],
    top_k: int,
    no_llm: bool,
    as_json: bool,
    compact: bool = False,
) -> None:
    cfg = _load_cfg(config, target_folder=target, data_dir=data_dir, db_path=db, device=device)
    with KnowledgeGraphStore(cfg.paths.db_path, embedding_dim=cfg.embedding.dimension) as store:
        cfg.embedding.dimension = store.embedding_dim
        emb = EmbeddingClient(cfg.embedding)
        llm = None if no_llm else LLMClient(cfg.llm)
        try:
            engine = HybridSearchEngine(
                store=store,
                embedding_client=emb,
                llm_client=llm,
                config=cfg.search,
            )
            result = engine.search(
                query=query,
                top_k=top_k,
                synthesize_answer=not no_llm,
            )
        finally:
            emb.close()
            if llm is not None:
                llm.close()

    if as_json:
        payload = (
            result.to_compact_dict(
                snippet_chars=cfg.search.snippet_chars,
                top_snippet_chars=cfg.search.top_snippet_chars,
                max_total_chars=cfg.search.compact_max_total_chars,
                citation_preview_chars=cfg.search.citation_preview_chars,
            )
            if compact
            else result.to_dict()
        )
        console.print_json(json.dumps(payload, ensure_ascii=False))
        return

    console.print(Panel(result.answer, title="Answer", border_style="green"))

    if result.hits:
        tbl = Table(title="Sources (File Location & Position in File)", show_lines=True)
        tbl.add_column("#", style="bold", width=3)
        tbl.add_column("File Location", style="cyan", overflow="fold")
        tbl.add_column("Position in File", style="magenta", overflow="fold")
        tbl.add_column("Signals", style="yellow")
        tbl.add_column("Excerpt", overflow="fold")

        for idx, hit in enumerate(result.hits, start=1):
            sig_parts = []
            if hit.vector_rank is not None:
                sig_parts.append(f"vec#{hit.vector_rank}")
            if hit.fts_rank is not None:
                sig_parts.append(f"fts#{hit.fts_rank}")
            if hit.graph_rank is not None:
                sig_parts.append(f"kg#{hit.graph_rank}")
            snippet = extract_query_snippet(hit.content, query, max_chars=180)
            tbl.add_row(
                str(idx),
                hit.file_path,
                hit.position_label,
                ", ".join(sig_parts),
                snippet,
            )
        console.print(tbl)

    if result.graph_context:
        kg_lines = [
            f"• [bold]{t['source']}[/bold] --[{t['relation']}]--> [bold]{t['target']}[/bold]"
            for t in result.graph_context[:10]
        ]
        console.print(Panel("\n".join(kg_lines), title="Knowledge Graph Context", border_style="blue"))


@app.command("search")
def cmd_search(
    query: str = typer.Argument(..., help="Question or search query."),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to doc_rag.toml."),
    target: Optional[Path] = typer.Option(None, "--target", help="Target document folder (uses its sibling .data/)."),
    data_dir: Optional[Path] = typer.Option(None, "--data-dir", help="Path to .data directory."),
    db: Optional[Path] = typer.Option(None, "--db", help="Override SQLite sqlite-vec DB path."),
    device: Optional[str] = typer.Option(None, "--device", help="Override device: cpu or cuda."),
    top_k: int = typer.Option(8, "--top-k", "-k", help="Number of ranked chunks to return."),
    no_llm: bool = typer.Option(False, "--no-llm", help="Skip LLM synthesis and return ranked evidence only."),
    as_json: bool = typer.Option(False, "--json", help="Emit structured JSON output."),
    compact: bool = typer.Option(
        False,
        "--compact",
        help="Emit token-lean query-focused snippets (or short citation stubs with LLM) in --json output.",
    ),
) -> None:
    """Hybrid search (sqlite-vec + FTS5 + KG): returns Answer + File Location + Position in File."""
    _run_search(query, config, target, data_dir, db, device, top_k, no_llm, as_json, compact)


@app.command("hybrid-search")
def cmd_hybrid_search(
    query: str = typer.Argument(..., help="Question or search query."),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to doc_rag.toml."),
    target: Optional[Path] = typer.Option(None, "--target", help="Target document folder (uses its sibling .data/)."),
    data_dir: Optional[Path] = typer.Option(None, "--data-dir", help="Path to .data directory."),
    db: Optional[Path] = typer.Option(None, "--db", help="Override SQLite sqlite-vec DB path."),
    device: Optional[str] = typer.Option(None, "--device", help="Override device: cpu or cuda."),
    top_k: int = typer.Option(8, "--top-k", "-k", help="Number of ranked chunks to return."),
    no_llm: bool = typer.Option(False, "--no-llm", help="Skip LLM synthesis and return ranked evidence only."),
    as_json: bool = typer.Option(False, "--json", help="Emit structured JSON output."),
    compact: bool = typer.Option(
        False,
        "--compact",
        help="Emit token-lean query-focused snippets (or short citation stubs with LLM) in --json output.",
    ),
) -> None:
    """Alias for `search`: Hybrid search returning Answer + File Location + Position in File."""
    _run_search(query, config, target, data_dir, db, device, top_k, no_llm, as_json, compact)


@app.command("serve-mcp")
def cmd_serve_mcp(
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to doc_rag.toml."),
    target: Optional[Path] = typer.Option(None, "--target", help="Target document folder (uses its sibling .data/)."),
    data_dir: Optional[Path] = typer.Option(None, "--data-dir", help="Path to .data directory."),
    db: Optional[Path] = typer.Option(None, "--db", help="Override SQLite sqlite-vec DB path."),
    transport: Optional[Literal["stdio", "streamable-http", "sse"]] = typer.Option(
        None,
        "--transport",
        "-t",
        help="MCP transport: stdio (default), streamable-http, or sse.",
    ),
    host: Optional[str] = typer.Option(None, "--host", help="HTTP bind host (for streamable-http/sse)."),
    port: Optional[int] = typer.Option(None, "--port", help="HTTP port (for streamable-http/sse)."),
) -> None:
    """Start the MCP service to query the Knowledge Graph and Hybrid Search."""
    cfg = _load_cfg(config, target_folder=target, data_dir=data_dir, db_path=db)
    if transport is not None:
        cfg.mcp.transport = transport
    if host is not None:
        cfg.mcp.host = host
    if port is not None:
        cfg.mcp.port = port

    if cfg.mcp.transport != "stdio":
        console.print(
            f"[green]Starting doc-rag MCP server[/green] ({cfg.mcp.transport}) "
            f"on http://{cfg.mcp.host}:{cfg.mcp.port} using DB {cfg.paths.db_path}"
        )
    run_mcp_server(cfg)


def _find_scoped_db_in_data_root(data_root: Path) -> Path | None:
    """Return a `knowledge_graph.db` inside a `.data/` container (direct or scoped subfolder)."""
    if not data_root.is_dir():
        return None
    direct = data_root / "knowledge_graph.db"
    if direct.is_file():
        return direct.resolve()
    scoped_dbs = sorted(
        (p.resolve() for p in data_root.glob("*/knowledge_graph.db") if p.is_file()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if scoped_dbs:
        return scoped_dbs[0]
    return None


def resolve_view_db_path(
    *,
    path: Optional[Path] = None,
    config: Optional[Path] = None,
    target: Optional[Path] = None,
    data_dir: Optional[Path] = None,
    db: Optional[Path] = None,
) -> tuple[AppConfig, Path]:
    """Resolve the target `knowledge_graph.db` path for `doc_rag view`."""
    resolved_target = target
    resolved_data_dir = data_dir
    resolved_db = db

    if path is not None and resolved_db is None and resolved_data_dir is None and resolved_target is None:
        candidate = path.expanduser().resolve()
        if candidate.is_file() or candidate.suffix.lower() in (".db", ".sqlite", ".sqlite3"):
            resolved_db = candidate
        elif (candidate / "knowledge_graph.db").is_file():
            resolved_data_dir = candidate
        elif (candidate / ".data" / "knowledge_graph.db").is_file():
            resolved_data_dir = candidate / ".data"
        else:
            # First check if `candidate` is an indexed target folder (sibling `.data/<target_name>/knowledge_graph.db`)
            probe_cfg = AppConfig()
            probe_cfg.apply_target_sibling_layout(candidate)
            if probe_cfg.paths.db_path.is_file():
                resolved_target = candidate
            elif (candidate / ".data").is_dir() and (scoped_db := _find_scoped_db_in_data_root(candidate / ".data")):
                resolved_data_dir = scoped_db.parent
            elif candidate.name == ".data" and (scoped_db := _find_scoped_db_in_data_root(candidate)):
                resolved_data_dir = scoped_db.parent
            else:
                resolved_target = candidate

    cfg = _load_cfg(
        config,
        target_folder=resolved_target,
        data_dir=resolved_data_dir,
        db_path=resolved_db,
    )
    db_path = cfg.paths.db_path

    # Convenience fallback if user runs `doc_rag view` from inside `.data/`, a scoped `.data/<name>/`,
    # or a parent directory containing `.data/<name>/knowledge_graph.db`
    if (
        not db_path.is_file()
        and path is None
        and target is None
        and data_dir is None
        and db is None
    ):
        cwd = Path.cwd().resolve()
        found = (
            _find_scoped_db_in_data_root(cwd)
            or _find_scoped_db_in_data_root(cwd / ".data")
        )
        if found is not None:
            db_path = found
            cfg.paths.db_path = found
            cfg.paths.data_dir = found.parent
            cfg.paths.hash_file = found.parent / "hashes.json"

    return cfg, db_path


@app.command("view")
def cmd_view(
    path: Optional[Path] = typer.Argument(
        None,
        help="Optional path to target folder, `.data` directory, or `knowledge_graph.db` (defaults to ./.data/knowledge_graph.db).",
    ),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to doc_rag.toml."),
    target: Optional[Path] = typer.Option(None, "--target", help="Target document folder (uses its sibling .data/)."),
    data_dir: Optional[Path] = typer.Option(None, "--data-dir", help="Path to .data directory."),
    db: Optional[Path] = typer.Option(None, "--db", help="Direct path to SQLite knowledge_graph.db."),
    host: Optional[str] = typer.Option(None, "--host", help="Web server bind host (default: 127.0.0.1)."),
    port: Optional[int] = typer.Option(None, "--port", "-p", help="Web server port (default: 9749)."),
    open_browser: Optional[bool] = typer.Option(
        None,
        "--open/--no-open",
        help="Automatically open the Lens UI in your default browser.",
    ),
) -> None:
    """Launch the doc-rag Lens web viewer to explore `.data/knowledge_graph.db` and linked file content."""
    cfg, db_path = resolve_view_db_path(
        path=path,
        config=config,
        target=target,
        data_dir=data_dir,
        db=db,
    )

    if not db_path.is_file():
        console.print(
            Panel(
                f"[red]Knowledge Graph database not found:[/red]\n  {db_path}\n\n"
                "Run [bold]doc_rag index <folder>[/bold] first, or pass a path:\n"
                "  [cyan]doc_rag view /path/to/my_docs[/cyan]\n"
                "  [cyan]doc_rag view /path/to/.data/knowledge_graph.db[/cyan]",
                title="doc-rag Lens",
                border_style="red",
            )
        )
        raise typer.Exit(code=1)

    bind_host = host or cfg.viewer.host
    bind_port = port or cfg.viewer.port
    should_open = cfg.viewer.open_browser if open_browser is None else open_browser
    display_host = "127.0.0.1" if bind_host in ("0.0.0.0", "::") else bind_host
    url = f"http://{display_host}:{bind_port}"

    meta = GraphDataService(db_path=db_path, config=cfg).get_meta()
    counts = meta["counts"]
    console.print(
        Panel(
            f"[bold cyan]URL:[/bold cyan]      [link={url}]{url}[/link]\n"
            f"[bold cyan]Database:[/bold cyan] {db_path}\n"
            f"[bold cyan]Graph:[/bold cyan]    {counts['documents']} documents · {counts['chunks']} chunks · "
            f"{counts['entities']} entities · {counts['relations']} relations\n"
            f"[dim]Press Ctrl+C to stop the server.[/dim]",
            title="doc-rag Lens — Knowledge Graph Viewer",
            border_style="cyan",
        )
    )

    run_viewer_server(
        db_path=db_path,
        config=cfg,
        host=bind_host,
        port=bind_port,
        open_browser=should_open,
    )


@app.command("convert")
def cmd_convert(
    folder: Path = typer.Argument(..., help="Folder or file to convert into sibling `.temp` Markdown."),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to doc_rag.toml."),
    temp_dir: Optional[Path] = typer.Option(None, "--temp-dir", help="Override sibling .temp directory."),
    device: Optional[str] = typer.Option(None, "--device", help="Override device: cpu or cuda."),
    with_ocr: bool = typer.Option(True, "--ocr/--no-ocr", help="Run LLM tool-call PaddleOCR on extracted images."),
) -> None:
    """Support tool: convert doc/docx/pdf/xlsx/xls/ppt/pptx/txt/md files into sibling `.temp/` Markdown before indexing."""
    cfg = _load_cfg(config, target_folder=folder, temp_dir=temp_dir, device=device)
    cfg.ocr.enabled = with_ocr
    root = folder.expanduser().resolve()
    files = discover_documents(root, cfg.converter.extensions)

    llm = LLMClient(cfg.llm)
    ocr_agent = ImageOCRAgent(llm, PaddleOCRService(cfg.ocr), cfg.ocr) if with_ocr else None
    try:
        for fpath in files:
            conv = convert_single_document(
                source_path=fpath,
                config=cfg,
                root_folder=root if root.is_dir() else root.parent,
                ocr_agent=ocr_agent,
                run_ocr=with_ocr,
                on_status=lambda m: console.print(f"  [dim]{m}[/dim]"),
            )
            console.print(
                f"[green]Converted[/green] {fpath.name} -> {conv.temp_md_path} "
                f"(images={len(conv.images)}, ocr_tool_calls={conv.ocr_tool_calls_used})"
            )
    finally:
        llm.close()


@app.command("ocr")
def cmd_ocr(
    image: Path = typer.Argument(..., help="Image file to parse with OCR into Markdown / Markdown table."),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to doc_rag.toml."),
    device: Optional[str] = typer.Option(None, "--device", help="Override device: cpu or cuda."),
    engine: Optional[Literal["rapidocr", "paddleocr", "auto"]] = typer.Option(
        None,
        "--engine",
        help="Override OCR engine: rapidocr (fast CPU ONNX, default), paddleocr, or auto.",
    ),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Optional path to write Markdown output."),
) -> None:
    """Run OCR (RapidOCR default, or PaddleOCR) directly on an image and output Markdown tables."""
    cfg = _load_cfg(config, device=device)
    if engine is not None:
        cfg.ocr.engine = engine
    service = PaddleOCRService(cfg.ocr)
    result = service.parse_image_to_markdown(image, prefer_markdown_table=True)
    md = result["markdown"]
    if output is not None:
        output.write_text(md, encoding="utf-8")
        console.print(f"[green]Saved OCR Markdown[/green] -> {output}")
    else:
        console.print(md)


@app.command("status")
def cmd_status(
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to doc_rag.toml."),
    target: Optional[Path] = typer.Option(None, "--target", help="Target document folder (uses its sibling .data/)."),
    data_dir: Optional[Path] = typer.Option(None, "--data-dir", help="Path to .data directory."),
    db: Optional[Path] = typer.Option(None, "--db", help="Override SQLite sqlite-vec DB path."),
) -> None:
    """Display Knowledge Graph statistics and indexed documents."""
    cfg = _load_cfg(config, target_folder=target, data_dir=data_dir, db_path=db)
    with KnowledgeGraphStore(cfg.paths.db_path, embedding_dim=cfg.embedding.dimension) as store:
        stats = store.get_stats()
        docs = store.list_documents()

    st_tbl = Table(title="doc-rag Knowledge Graph Status", show_header=False)
    st_tbl.add_column("Field", style="bold cyan")
    st_tbl.add_column("Value")
    for key in (
        "db_path",
        "sqlite_vec_version",
        "embedding_provider",
        "embedding_model",
        "embedding_dim",
        "documents",
        "chunks",
        "entities",
        "relations",
    ):
        st_tbl.add_row(key, str(stats.get(key, "")))
    console.print(st_tbl)

    if docs:
        d_tbl = Table(title="Indexed Documents")
        d_tbl.add_column("File Name", style="bold cyan")
        d_tbl.add_column("File Path", overflow="fold")
        d_tbl.add_column("Chunks", justify="right")
        d_tbl.add_column("SHA-256 (prefix)")
        d_tbl.add_column("Temp Markdown", overflow="fold")
        for d in docs:
            d_tbl.add_row(
                d["file_name"],
                d["file_path"],
                str(d["chunk_count"]),
                str(d["file_hash"])[:12],
                d["temp_md_path"],
            )
        console.print(d_tbl)


@app.command("init")
def cmd_init(
    output: Path = typer.Option(Path("doc_rag.toml"), "--output", "-o", help="Destination config file."),
    device: Literal["cpu", "cuda"] = typer.Option("cpu", "--device", help="Target hardware: cpu or cuda."),
    force: bool = typer.Option(False, "--force", help="Overwrite existing config file."),
) -> None:
    """Create a starter `doc_rag.toml` configured for MiniCPM5 GGUF 4-bit on CPU or CUDA."""
    target = output.expanduser().resolve()
    if target.exists() and not force:
        console.print(f"[yellow]{target} already exists. Use --force to overwrite.[/yellow]")
        raise typer.Exit(code=1)

    ngl = 99 if device == "cuda" else 0
    template = f"""# Generated by doc-rag {__version__}

[paths]
temp_dir = ".temp"
data_dir = ".data"
db_path = ".data/knowledge_graph.db"
hash_file = ".data/hashes.json"

[llm]
backend = "llama-server"
base_url = "http://127.0.0.1:9992/v1"
model = "LFM2.5-1.2B-Instruct-Q4_K_M"
model_path = "models/LFM2.5-1.2B-Instruct-Q4_K_M.gguf"
device = "{device}"
n_gpu_layers = {ngl}
context_size = 8192
cache_type_k = "q8_0"
cache_type_v = "q8_0"
temperature = 0.2
min_p = 0.0
enable_thinking = false
max_tokens = 2048

[embedding]
provider = "sentence-transformers"
base_url = "http://127.0.0.1:9993/v1"
model = "harrier-oss-v1-270m"
fastembed_model = "nomic-ai/nomic-embed-text-v1.5-Q"
sentence_transformers_model = "microsoft/harrier-oss-v1-270m"
dtype = "float32"
cache_dir = "models/embeddings"
dimension = 640
fallback_to_fastembed = true
fallback_to_hash = true

[ocr]
enabled = true
engine = "rapidocr"
rapidocr_model = "medium"
rapidocr_backend = "auto"
device = "{device}"
lang = "auto"
use_angle_cls = false
workers = 0
intra_op_threads = 0
use_structure_v3 = true
use_llm_tool_calling = false
auto_fallback_unparsed = true
enable_quality_retry = true
min_confidence = 0.78
retry_engine = "rapidocr_server"
retry_llm_model = ""
retry_llm_base_url = ""

[converter]
backend = "builtin"
extensions = [".doc", ".docx", ".pdf", ".xlsx", ".xls", ".ppt", ".pptx", ".txt", ".md"]
render_scanned_pdf_pages = true
extract_pdf_embedded_images = false

[indexing]
chunk_size = 600
chunk_overlap = 100
extract_kg_with_llm = false
max_entities_per_chunk = 12
kg_batch_chars = 3200
kg_batch_max_chunks = 4
kg_compact_schema = true
kg_use_json_schema = true
kg_max_tokens = 384
kg_smart_routing = true
kg_min_chunk_chars = 140
kg_skip_tables = true
kg_cache_enabled = true
kg_concurrency = 0

[search]
top_k = 8
vector_weight = 0.67
fts_weight = 0.33
graph_weight = 0.0
auto_enable_linked_graph = true
linked_graph_weight = 0.15
graph_hops = 1
snippet_chars = 380
top_snippet_chars = 1150
compact_max_total_chars = 2600
citation_preview_chars = 160

[mcp]
transport = "stdio"
host = "127.0.0.1"
port = 8765

[viewer]
host = "127.0.0.1"
port = 9749
open_browser = true
"""
    target.write_text(template, encoding="utf-8")
    console.print(f"[green]Created[/green] {target} (device={device})")


@app.command("doctor")
def cmd_doctor(
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to doc_rag.toml."),
) -> None:
    """Check cross-platform dependencies (llama.cpp, CUDA, sqlite-vec, PaddleOCR, document tools)."""
    cfg = _load_cfg(config)
    tbl = Table(title=f"doc-rag {__version__} Environment Doctor ({platform.system()} {platform.machine()})")
    tbl.add_column("Component", style="bold cyan")
    tbl.add_column("Status")
    tbl.add_column("Details")

    # 1. sqlite-vec
    try:
        import sqlite_vec

        c = sqlite3.connect(":memory:")
        c.enable_load_extension(True)
        sqlite_vec.load(c)
        sv, vv = c.execute("SELECT sqlite_version(), vec_version()").fetchone()
        c.close()
        tbl.add_row("sqlite-vec", "[green]OK[/green]", f"sqlite {sv}, vec {vv}")
    except Exception as exc:
        tbl.add_row("sqlite-vec", "[red]MISSING[/red]", str(exc))

    # 2. llama.cpp chat LLM server & binary
    llama_bin = shutil.which(cfg.llm.llama_server_bin)
    with LLMClient(cfg.llm) as llm:
        ok, msg = llm.health_check()
    tbl.add_row(
        "llama.cpp LLM",
        "[green]OK[/green]" if ok else "[yellow]OFFLINE[/yellow]",
        f"{msg} (thinking={'on' if cfg.llm.enable_thinking else 'off'}, binary: {llama_bin or 'not on PATH'})",
    )

    # 3. Embedding server / local embeddings
    if cfg.embedding.provider == "llama-server":
        embed_probe_cfg = cfg.llm.model_copy(update={"base_url": cfg.embedding.base_url})
        with LLMClient(embed_probe_cfg) as emb_srv:
            emb_ok, emb_msg = emb_srv.health_check()
        tbl.add_row(
            "Embedding Server",
            "[green]OK[/green]" if emb_ok else "[yellow]OFFLINE[/yellow]",
            f"{emb_msg} (model={cfg.embedding.model}, dim={cfg.embedding.dimension})",
        )
    elif cfg.embedding.provider == "sentence-transformers":
        try:
            import importlib.metadata as importlib_metadata
            import sentence_transformers  # type: ignore[import-not-found]  # noqa: F401

            try:
                st_ver = f"v{importlib_metadata.version('sentence-transformers')}"
            except importlib_metadata.PackageNotFoundError:
                st_ver = "installed"
            tbl.add_row(
                "Local Embeddings",
                "[green]OK[/green]",
                f"sentence-transformers {st_ver} (model={cfg.embedding.sentence_transformers_model}, dim={cfg.embedding.dimension})",
            )
        except ImportError:
            tbl.add_row(
                "Local Embeddings",
                "[yellow]NOT INSTALLED[/yellow]",
                f"Install local embeddings: `pip install sentence-transformers` (model={cfg.embedding.sentence_transformers_model})",
            )

    try:
        import importlib.metadata as importlib_metadata
        import fastembed  # type: ignore[import-not-found]  # noqa: F401

        try:
            fe_ver = f"v{importlib_metadata.version('fastembed')}"
        except importlib_metadata.PackageNotFoundError:
            fe_ver = "installed"
        tbl.add_row(
            "Local Embeddings",
            "[green]OK[/green]",
            f"fastembed {fe_ver} (provider={cfg.embedding.provider}, fallback_model={cfg.embedding.fastembed_model}, dim={cfg.embedding.dimension})",
        )
    except ImportError:
        tbl.add_row(
            "Local Embeddings",
            "[yellow]NOT INSTALLED[/yellow]" if cfg.embedding.provider == "fastembed" else "[dim]OPTIONAL[/dim]",
            f"Install local ONNX embeddings: `pip install fastembed` (configured provider={cfg.embedding.provider})",
        )

    # 4. CUDA availability
    nvsmi = shutil.which("nvidia-smi")
    tbl.add_row(
        "CUDA / GPU",
        "[green]DETECTED[/green]" if nvsmi else "[dim]CPU-ONLY[/dim]",
        f"nvidia-smi: {nvsmi or 'not found'} (configured device={cfg.llm.device})",
    )

    # 4. OCR engines (RapidOCR default + optional PaddleOCR)
    try:
        import importlib.metadata as importlib_metadata
        import rapidocr  # type: ignore[import-not-found]  # noqa: F401

        try:
            ro_label = f"v{importlib_metadata.version('rapidocr')}"
        except importlib_metadata.PackageNotFoundError:
            ro_label = "installed"
        tbl.add_row(
            "RapidOCR (ONNX)",
            "[green]OK[/green]",
            f"{ro_label} (configured engine={cfg.ocr.engine}, device={cfg.ocr.device})",
        )
    except ImportError:
        try:
            import rapidocr_onnxruntime  # type: ignore[import-not-found]  # noqa: F401

            tbl.add_row(
                "RapidOCR (ONNX)",
                "[green]OK[/green]",
                f"rapidocr-onnxruntime (configured engine={cfg.ocr.engine}, device={cfg.ocr.device})",
            )
        except ImportError:
            tbl.add_row(
                "RapidOCR (ONNX)",
                "[yellow]NOT INSTALLED[/yellow]" if cfg.ocr.engine in ("rapidocr", "auto") else "[dim]OPTIONAL[/dim]",
                "Install fast CPU OCR: `pip install rapidocr onnxruntime`",
            )

    try:
        import paddleocr  # type: ignore[import-not-found]

        has_v3 = hasattr(paddleocr, "PPStructureV3")
        tbl.add_row(
            "PaddleOCR",
            "[green]OK[/green]",
            f"installed (PPStructureV3={'yes' if has_v3 else 'no'}, device={cfg.ocr.device})",
        )
    except ImportError:
        tbl.add_row(
            "PaddleOCR",
            "[yellow]NOT INSTALLED[/yellow]" if cfg.ocr.engine == "paddleocr" else "[dim]OPTIONAL[/dim]",
            "Optional heavy engine (set ocr.engine='paddleocr'): `pip install paddlepaddle paddleocr`",
        )

    # 5. Legacy .doc / .ppt support
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    antiword = shutil.which("antiword")
    doc_tools = ", ".join(x for x in (soffice, antiword) if x) or "none (optional; needed only for legacy .doc/.ppt)"
    tbl.add_row(
        "Legacy .doc/.ppt",
        "[green]OK[/green]" if (soffice or antiword) else "[dim]OPTIONAL[/dim]",
        doc_tools,
    )

    console.print(tbl)
