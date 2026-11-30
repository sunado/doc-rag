"""Shared converter utilities: SHA-256 hashing, file discovery, and location/image markers."""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Any

from doc_rag.models import ExtractedImage

DEFAULT_IGNORE_DIRS = {
    ".temp",
    ".data",
    ".doc_rag",
    ".tools",
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    "node_modules",
    ".pytest_cache",
}

LOC_MARKER_RE = re.compile(r'<!--\s*doc_rag:loc\s+label="([^"]+)"\s*-->')
IMAGE_PLACEHOLDER_RE = re.compile(
    r'<!--\s*doc_rag:image\s+id="([^"]+)"\s+path="([^"]+)"\s+loc="([^"]*)"\s*-->'
)


def compute_file_hash(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            hasher.update(buf)
    return hasher.hexdigest()


def normalize_file_path(path: Path) -> str:
    """Return a consistent resolved POSIX-like string path suitable for SQLite keys on Windows/Linux."""
    return str(path.resolve())


def discover_documents(
    folder: Path,
    extensions: list[str],
    ignore_dirs: set[str] | None = None,
) -> list[Path]:
    """Recursively discover supported document files in `folder`, skipping temp/internal dirs."""
    root = folder.expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Folder not found: {root}")
    if root.is_file():
        return [root]

    ext_set = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in extensions}
    ignored = ignore_dirs if ignore_dirs is not None else DEFAULT_IGNORE_DIRS

    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in ignored and not d.startswith("."))
        for fname in sorted(filenames):
            if fname.startswith("~$") or fname.startswith("."):
                continue
            fpath = Path(dirpath) / fname
            if fpath.suffix.lower() in ext_set:
                found.append(fpath.resolve())
    return found


def make_location_marker(label: str) -> str:
    safe_label = label.replace('"', "'")
    return f'<!-- doc_rag:loc label="{safe_label}" -->'


def make_image_placeholder(image_id: str, image_path: Path, location_label: str) -> str:
    safe_path = image_path.resolve().as_posix().replace('"', "")
    safe_loc = location_label.replace('"', "'")
    return f'<!-- doc_rag:image id="{image_id}" path="{safe_path}" loc="{safe_loc}" -->'


def doc_slug(source_path: Path, root_folder: Path | None = None) -> str:
    """Create a collision-free cross-platform slug for `.temp/` output paths."""
    resolved = source_path.resolve()
    short_hash = hashlib.sha1(str(resolved).encode("utf-8")).hexdigest()[:8]
    if root_folder is not None:
        try:
            rel = resolved.relative_to(root_folder.resolve())
            stem = "_".join(rel.with_suffix("").parts)
        except ValueError:
            stem = resolved.stem
    else:
        stem = resolved.stem
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("_") or "doc"
    return f"{safe}_{short_hash}"


def rows_to_markdown_table(rows: list[list[str]]) -> str:
    """Render a 2D list of string cells as a clean GitHub-Flavored Markdown table."""
    cleaned_rows: list[list[str]] = []
    for row in rows:
        cells = [" ".join(str(c or "").replace("\r", " ").replace("\n", " ").split()).replace("|", "\\|") for c in row]
        if any(cells):
            cleaned_rows.append(cells)

    if not cleaned_rows:
        return ""

    max_cols = max(len(r) for r in cleaned_rows)
    padded = [r + [""] * (max_cols - len(r)) for r in cleaned_rows]
    header = padded[0]
    body = padded[1:]

    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * max_cols) + " |",
    ]
    for row in body:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


class ConversionOutput:
    """Intermediate conversion result before LLM OCR tool resolution."""

    def __init__(
        self,
        markdown: str,
        images: list[ExtractedImage] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.markdown = markdown
        self.images = images or []
        self.metadata = metadata or {}
