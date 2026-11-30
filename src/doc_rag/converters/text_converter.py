"""Plain text (.txt) and Markdown (.md) converter with local image detection."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

from doc_rag.converters.base import (
    ConversionOutput,
    make_image_placeholder,
    make_location_marker,
)
from doc_rag.models import ExtractedImage

_MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")


def convert_text_or_markdown(source_path: Path, assets_dir: Path) -> ConversionOutput:
    """Read `.txt` or `.md` cleanly (UTF-8 with fallback) and register linked local images for OCR."""
    try:
        content = source_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        content = source_path.read_text(encoding="latin-1", errors="replace")

    images: list[ExtractedImage] = []
    if source_path.suffix.lower() == ".md":
        assets_dir.mkdir(parents=True, exist_ok=True)
        img_counter = 0

        def _attach_ocr_placeholder(match: re.Match[str]) -> str:
            nonlocal img_counter
            alt_text = match.group(1).strip()
            raw_target = match.group(2).strip().split()[0].strip("<>")
            if raw_target.startswith(("http://", "https://", "data:")):
                return match.group(0)
            candidate = (source_path.parent / raw_target).resolve()
            if not candidate.exists() or not candidate.is_file():
                return match.group(0)

            img_counter += 1
            img_id = f"md_img{img_counter:03d}"
            copied = assets_dir / f"{img_id}{candidate.suffix.lower() or '.png'}"
            shutil.copy2(candidate, copied)
            loc_label = f"Markdown image '{alt_text or candidate.name}'"
            placeholder = make_image_placeholder(img_id, copied, loc_label)
            images.append(
                ExtractedImage(
                    image_id=img_id,
                    image_path=copied,
                    source_file=source_path,
                    location_label=loc_label,
                    caption=alt_text,
                    placeholder_token=placeholder,
                )
            )
            return f"{match.group(0)}\n\n{placeholder}"

        content = _MD_IMAGE_RE.sub(_attach_ocr_placeholder, content)

    header = make_location_marker("Document")
    markdown = f"{header}\n{content.rstrip()}\n"
    return ConversionOutput(markdown=markdown, images=images)
