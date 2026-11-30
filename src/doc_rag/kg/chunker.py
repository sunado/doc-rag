"""Structure-aware Markdown chunker preserving exact file location, page/sheet, section, line, and char offsets."""

from __future__ import annotations

import re
from pathlib import Path

from doc_rag.converters.base import LOC_MARKER_RE, normalize_file_path
from doc_rag.models import ChunkRecord, SourcePosition

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


def chunk_markdown_document(
    markdown: str,
    source_path: Path,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[ChunkRecord]:
    """Split converted Markdown into overlapping chunks with exact positional metadata."""
    file_path_str = normalize_file_path(source_path)
    file_name = source_path.name
    is_plain_text_source = source_path.suffix.lower() in {".txt", ".md"}

    lines = markdown.splitlines(keepends=True)
    if not lines:
        return []

    # Build line metadata: (1-based line_no, char_start, char_end, text, page_or_sheet, section_title, is_marker)
    line_records: list[dict[str, object]] = []
    cur_loc = "Document"
    cur_section = ""
    char_cursor = 0
    synthetic_marker_offset = 0

    for raw_idx, raw_line in enumerate(lines, start=1):
        line_start = char_cursor
        line_end = char_cursor + len(raw_line)
        char_cursor = line_end
        stripped = raw_line.strip()

        loc_match = LOC_MARKER_RE.fullmatch(stripped)
        if loc_match:
            cur_loc = loc_match.group(1).strip()
            if is_plain_text_source and raw_idx == 1:
                synthetic_marker_offset = 1
            continue

        heading_match = _HEADING_RE.match(stripped)
        if heading_match:
            cur_section = heading_match.group(2).strip()

        logical_line_no = max(1, raw_idx - synthetic_marker_offset)
        line_records.append(
            {
                "line_no": logical_line_no,
                "char_start": line_start,
                "char_end": line_end,
                "text": raw_line,
                "loc": cur_loc,
                "section": cur_section,
            }
        )

    if not line_records:
        return []

    # Group contiguous lines by (loc, section) so chunks don't blindly mix unrelated pages/sheets
    # while still allowing packing small sections up to chunk_size if they share the same loc.
    chunks: list[ChunkRecord] = []
    n = len(line_records)
    idx = 0
    chunk_index = 0

    while idx < n:
        start_idx = idx
        first_loc = str(line_records[start_idx]["loc"])
        buf_parts: list[str] = []
        buf_len = 0
        last_idx = start_idx

        while idx < n:
            rec = line_records[idx]
            rec_loc = str(rec["loc"])
            rec_text = str(rec["text"])

            # Flush when moving to a new page/sheet if we already collected content
            if buf_parts and rec_loc != first_loc:
                break

            if buf_parts and (buf_len + len(rec_text) > chunk_size):
                break

            buf_parts.append(rec_text)
            buf_len += len(rec_text)
            last_idx = idx
            idx += 1

        content = "".join(buf_parts).strip()
        if content:
            start_rec = line_records[start_idx]
            end_rec = line_records[last_idx]
            # Pick the most specific non-empty section title inside this chunk
            section_title = str(start_rec["section"])
            if not section_title:
                for k in range(start_idx, last_idx + 1):
                    sec = str(line_records[k]["section"])
                    if sec:
                        section_title = sec
                        break

            pos = SourcePosition(
                file_path=file_path_str,
                file_name=file_name,
                page_or_sheet=first_loc,
                section_title=section_title,
                start_line=int(start_rec["line_no"]),
                end_line=int(end_rec["line_no"]),
                char_start=int(start_rec["char_start"]),
                char_end=int(end_rec["char_end"]),
            )
            chunks.append(
                ChunkRecord(
                    chunk_index=chunk_index,
                    content=content,
                    position=pos,
                )
            )
            chunk_index += 1

        # Advance with character overlap within the same page/sheet
        if idx >= n:
            break
        if str(line_records[idx]["loc"]) != first_loc or chunk_overlap <= 0:
            continue

        # Walk back from `idx` until we cover `chunk_overlap` chars (never stepping back to start_idx)
        overlap_chars = 0
        back_idx = idx
        while back_idx > start_idx + 1 and overlap_chars < chunk_overlap:
            back_idx -= 1
            overlap_chars += len(str(line_records[back_idx]["text"]))
        idx = back_idx

    return chunks
