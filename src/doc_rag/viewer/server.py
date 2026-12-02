"""Starlette + Uvicorn web server for doc-rag Lens (Knowledge Graph & File Content Viewer)."""

from __future__ import annotations

import mimetypes
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any
from urllib.parse import quote

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from doc_rag.config import AppConfig
from doc_rag.viewer.service import GraphDataService

STATIC_DIR = Path(__file__).resolve().parent / "static"

_INLINE_MEDIA_TYPES = {
    ".pdf": "application/pdf",
    ".md": "text/plain; charset=utf-8",
    ".markdown": "text/plain; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
    ".csv": "text/plain; charset=utf-8",
    ".tsv": "text/plain; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".yaml": "text/plain; charset=utf-8",
    ".yml": "text/plain; charset=utf-8",
    ".toml": "text/plain; charset=utf-8",
    ".xml": "application/xml; charset=utf-8",
    ".html": "text/html; charset=utf-8",
    ".htm": "text/html; charset=utf-8",
    ".log": "text/plain; charset=utf-8",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
    ".svg": "image/svg+xml",
}


def _build_content_disposition(disposition: str, file_name: str) -> str:
    """Build RFC 5987 safe Content-Disposition supporting Unicode filenames."""
    ascii_fallback = (
        file_name.encode("ascii", "ignore").decode("ascii").replace('"', "").replace("\\", "").strip()
        or "document"
    )
    utf8_quoted = quote(file_name, safe="")
    return f'{disposition}; filename="{ascii_fallback}"; filename*=UTF-8\'\'{utf8_quoted}'


def _parse_int_param(value: str | None, default: int | None = None) -> int | None:
    if value is None or value == "":
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _parse_bool_param(value: str | None, default: bool = False) -> bool:
    if value is None or value == "":
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def create_viewer_app(
    db_path: Path,
    config: AppConfig | None = None,
) -> Starlette:
    """Create the ASGI Starlette application serving doc-rag Lens UI and JSON API."""
    service = GraphDataService(db_path=db_path, config=config)

    async def index_page(_request: Request) -> Response:
        index_file = STATIC_DIR / "index.html"
        if not index_file.is_file():
            return HTMLResponse("<h1>doc-rag Lens static UI missing</h1>", status_code=500)
        return HTMLResponse(
            index_file.read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-cache"},
        )

    async def api_meta(_request: Request) -> JSONResponse:
        return JSONResponse(service.get_meta())

    async def api_graph(request: Request) -> JSONResponse:
        qp = request.query_params
        include_docs = _parse_bool_param(qp.get("include_docs"), default=True)
        doc_id = _parse_int_param(qp.get("doc_id"), default=None)
        entity_type = qp.get("entity_type") or None
        relation_type = qp.get("relation_type") or None
        max_nodes = _parse_int_param(qp.get("max_nodes"), default=800)
        if max_nodes is None:
            max_nodes = 800
        payload = service.get_graph(
            include_docs=include_docs,
            doc_id=doc_id,
            entity_type=entity_type,
            relation_type=relation_type,
            max_nodes=max_nodes,
        )
        return JSONResponse(payload)

    async def api_entity_detail(request: Request) -> JSONResponse:
        entity_id = int(request.path_params["entity_id"])
        data = service.get_entity_detail(entity_id)
        if data is None:
            return JSONResponse({"error": f"Entity {entity_id} not found"}, status_code=404)
        return JSONResponse(data)

    async def api_entity_expand(request: Request) -> JSONResponse:
        entity_id = int(request.path_params["entity_id"])
        qp = request.query_params
        hops = _parse_int_param(qp.get("hops"), default=1) or 1
        direction = qp.get("direction") or "both"
        limit = _parse_int_param(qp.get("limit"), default=120) or 120
        return JSONResponse(
            service.expand_entity(entity_id, hops=hops, direction=direction, limit=limit)
        )

    async def api_documents(_request: Request) -> JSONResponse:
        docs = service.list_documents()
        return JSONResponse({"count": len(docs), "documents": docs})

    async def api_document_original(request: Request) -> JSONResponse:
        doc_id = int(request.path_params["doc_id"])
        data = service.get_document_original(doc_id)
        if data is None:
            return JSONResponse({"error": f"Document {doc_id} not found"}, status_code=404)
        return JSONResponse(data)

    async def api_document_content(request: Request) -> JSONResponse:
        doc_id = int(request.path_params["doc_id"])
        include_content = _parse_bool_param(
            request.query_params.get("include_content"), default=True
        )
        data = service.get_document_content(doc_id, include_content=include_content)
        if data is None:
            return JSONResponse({"error": f"Document {doc_id} not found"}, status_code=404)
        return JSONResponse(data)

    async def api_document_raw(request: Request) -> Response:
        doc_id = int(request.path_params["doc_id"])
        resolved = service.get_raw_document_path(doc_id)
        if resolved is None:
            return JSONResponse(
                {"error": f"Source file for document {doc_id} is unavailable on disk"},
                status_code=404,
            )
        file_path, file_name = resolved
        ext = file_path.suffix.lower()
        download = _parse_bool_param(request.query_params.get("download"), default=False)
        media_type = _INLINE_MEDIA_TYPES.get(ext) or mimetypes.guess_type(file_name)[0] or "application/octet-stream"
        disposition = "attachment" if download or ext not in _INLINE_MEDIA_TYPES else "inline"
        return FileResponse(
            path=str(file_path),
            media_type=media_type,
            headers={"Content-Disposition": _build_content_disposition(disposition, file_name)},
        )

    async def api_chunk_detail(request: Request) -> JSONResponse:
        chunk_id = int(request.path_params["chunk_id"])
        window = _parse_int_param(request.query_params.get("window"), default=1)
        if window is None:
            window = 1
        window = max(0, min(5, window))
        data = service.get_chunk_detail(chunk_id, window=window)
        if data is None:
            return JSONResponse({"error": f"Chunk {chunk_id} not found"}, status_code=404)
        return JSONResponse(data)

    async def api_architecture(_request: Request) -> JSONResponse:
        return JSONResponse(service.get_architecture())

    async def api_search(request: Request) -> JSONResponse:
        qp = request.query_params
        query = qp.get("q") or ""
        top_k = _parse_int_param(qp.get("top_k"), default=10) or 10
        mode = qp.get("mode") or "lexical"
        synthesize = _parse_bool_param(qp.get("synthesize"), default=False)
        try:
            result = service.search(query=query, top_k=top_k, mode=mode, synthesize=synthesize)
            return JSONResponse(result)
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=500)

    routes: list[Any] = [
        Route("/", index_page, methods=["GET"]),
        Route("/api/meta", api_meta, methods=["GET"]),
        Route("/api/graph", api_graph, methods=["GET"]),
        Route("/api/entities/{entity_id:int}", api_entity_detail, methods=["GET"]),
        Route("/api/entities/{entity_id:int}/expand", api_entity_expand, methods=["GET"]),
        Route("/api/documents", api_documents, methods=["GET"]),
        Route("/api/documents/{doc_id:int}/original", api_document_original, methods=["GET"]),
        Route("/api/documents/{doc_id:int}/content", api_document_content, methods=["GET"]),
        Route("/api/documents/{doc_id:int}/raw", api_document_raw, methods=["GET"]),
        Route("/api/chunks/{chunk_id:int}", api_chunk_detail, methods=["GET"]),
        Route("/api/architecture", api_architecture, methods=["GET"]),
        Route("/api/search", api_search, methods=["GET"]),
    ]

    if STATIC_DIR.is_dir():
        routes.append(Mount("/static", app=StaticFiles(directory=str(STATIC_DIR)), name="static"))

    app = Starlette(routes=routes)
    app.state.service = service
    return app


def _open_browser_delayed(url: str, delay_seconds: float = 0.7) -> None:
    def _worker() -> None:
        time.sleep(delay_seconds)
        try:
            webbrowser.open(url)
        except Exception:
            pass

    threading.Thread(target=_worker, daemon=True).start()


def run_viewer_server(
    db_path: Path,
    config: AppConfig | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 9749,
    open_browser: bool = True,
    log_level: str = "warning",
) -> None:
    """Start the doc-rag Lens web server on `http://<host>:<port>`."""
    app = create_viewer_app(db_path=db_path, config=config)
    display_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    url = f"http://{display_host}:{port}"
    if open_browser:
        _open_browser_delayed(url)
    uvicorn.run(app, host=host, port=port, log_level=log_level)
