"""Structure-aware Markdown chunker preserving exact file location, page/sheet, section, line, and char offsets."""

from __future__ import annotations

import re
from pathlib import Path

from doc_rag.converters.base import LOC_MARKER_RE, normalize_file_path
from doc_rag.models import ChunkRecord, SourcePosition

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_TABLE_SEP_CELL_RE = re.compile(r"^:?-{2,}:?$")


def _is_md_table_line(stripped: str) -> bool:
    return stripped.startswith("|") and stripped.endswith("|") and stripped.count("|") >= 2


def _is_md_table_sep_line(stripped: str) -> bool:
    if not _is_md_table_line(stripped):
        return False
    cells = [c.strip() for c in stripped.strip("|").split("|")]
    return bool(cells) and all(_TABLE_SEP_CELL_RE.match(c) for c in cells if c) and any("-" in c for c in cells)


def chunk_markdown_document(
    markdown: str,
    source_path: Path,
    chunk_size: int = 2000,
    chunk_overlap: int = 250,
) -> list[ChunkRecord]:
    """Split converted Markdown into overlapping chunks with exact positional metadata.

    Preserves Markdown table headers across split chunks so continuation chunks remain
    self-contained for vector, FTS, KG, and LLM table queries.
    """
    file_path_str = normalize_file_path(source_path)
    file_name = source_path.name
    is_plain_text_source = source_path.suffix.lower() in {".txt", ".md"}

    lines = markdown.splitlines(keepends=True)
    if not lines:
        return []

    # Build line metadata: (1-based line_no, char_start, char_end, text, page_or_sheet, section_title)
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
                "stripped": stripped,
                "loc": cur_loc,
                "section": cur_section,
                "table_header": "",
            }
        )

    if not line_records:
        return []

    # Annotate contiguous GFM table data rows with their active header + separator block
    n = len(line_records)
    active_table_header = ""
    active_table_loc = ""
    i = 0
    while i < n:
        st = str(line_records[i]["stripped"])
        loc = str(line_records[i]["loc"])
        if loc != active_table_loc:
            active_table_header = ""
            active_table_loc = loc
        if (
            i + 1 < n
            and _is_md_table_line(st)
            and str(line_records[i + 1]["loc"]) == loc
            and _is_md_table_sep_line(str(line_records[i + 1]["stripped"]))
        ):
            hdr_block = f"{str(line_records[i]['text']).rstrip()}\n{str(line_records[i + 1]['text']).rstrip()}\n"
            active_table_header = hdr_block
            active_table_loc = loc
            i += 2
            continue
        if active_table_header and _is_md_table_line(st) and not _is_md_table_sep_line(st):
            line_records[i]["table_header"] = active_table_header
        else:
            active_table_header = ""
        i += 1

    # Group contiguous lines by loc up to chunk_size, repeating table headers on split table chunks
    chunks: list[ChunkRecord] = []
    idx = 0
    chunk_index = 0

    while idx < n:
        start_idx = idx
        first_loc = str(line_records[start_idx]["loc"])
        start_table_hdr = str(line_records[start_idx]["table_header"])
        buf_parts: list[str] = []
        buf_len = 0
        if start_table_hdr:
            buf_parts.append(start_table_hdr)
            buf_len += len(start_table_hdr)
        last_idx = start_idx

        while idx < n:
            rec = line_records[idx]
            rec_loc = str(rec["loc"])
            rec_text = str(rec["text"])

            # Flush when moving to a new page/sheet if we already collected real content
            if idx > start_idx and rec_loc != first_loc:
                break

            if idx > start_idx and (buf_len + len(rec_text) > chunk_size):
                # Avoid stranding a table header + separator at the very end of a chunk with 0 data rows
                prev_st = str(line_records[idx - 1]["stripped"])
                if _is_md_table_sep_line(prev_st) and _is_md_table_line(str(rec["stripped"])):
                    buf_parts.append(rec_text)
                    buf_len += len(rec_text)
                    last_idx = idx
                    idx += 1
                break

            buf_parts.append(rec_text)
            buf_len += len(rec_text)
            last_idx = idx
            idx += 1

        content = "".join(buf_parts).strip()
        if content:
            start_rec = line_records[start_idx]
            end_rec = line_records[last_idx]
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

        # Advance with character overlap within the same page/sheet (skip overlap inside pure split tables
        # so rows aren't duplicated unnecessarily while headers are cleanly repeated)
        if idx >= n:
            break
        if str(line_records[idx]["loc"]) != first_loc or chunk_overlap <= 0:
            continue
        if str(line_records[idx]["table_header"]):
            continue

        overlap_chars = 0
        back_idx = idx
        while back_idx > start_idx + 1 and overlap_chars < chunk_overlap:
            back_idx -= 1
            overlap_chars += len(str(line_records[back_idx]["text"]))
        idx = back_idx

    return chunks
