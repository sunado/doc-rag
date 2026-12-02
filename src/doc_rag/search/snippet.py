"""Query-focused extractive snippet generator (EN + JA + GFM table aware).

Produces web-search-sized evidence snippets from 2,000-char chunks in <1 ms on CPU
without requiring a local chat LLM, while keeping GFM Markdown table headers intact.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from doc_rag.kg.languages import get_all_fts_stopwords

_TOKEN_RE = re.compile(
    r"[A-Za-z0-9_]+|[\u30a0-\u30ff\u30fc\u4e00-\u9fff\u3005]+|[\u3040-\u309f]+"
)
_MARKER_RE = re.compile(r"<!--\s*doc_rag:[^>]*-->\s*")
_BLANK_LINES_RE = re.compile(r"\n{3,}")
_TABLE_SEP_RE = re.compile(r"^\s*\|?(\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?\s*$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|(?<=[。！？])")
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+")

_STOPWORDS: frozenset[str] | None = None


def _stopwords() -> frozenset[str]:
    global _STOPWORDS
    if _STOPWORDS is None:
        _STOPWORDS = get_all_fts_stopwords()
    return _STOPWORDS


def _is_pure_hiragana(tok: str) -> bool:
    return bool(tok) and all("\u3040" <= ch <= "\u309f" for ch in tok)


def extract_query_terms(query: str) -> list[tuple[str, float]]:
    """Return weighted informative query terms ``[(term_lower, weight), ...]`` (EN + JA aware)."""
    raw_tokens = _TOKEN_RE.findall(query or "")
    if not raw_tokens:
        return []

    sw = _stopwords()
    seen_primary: set[str] = set()
    primary: list[tuple[str, float]] = []
    seen_all: set[str] = set()
    all_terms: list[tuple[str, float]] = []

    for tok in raw_tokens:
        low = tok.lower()
        weight = 1.0 + 0.12 * min(len(low), 8)
        if not low.isascii():
            weight += 0.25
        if low not in seen_all:
            seen_all.add(low)
            all_terms.append((low, weight))
        if len(low) < 2 or _is_pure_hiragana(low) or low in sw:
            continue
        if low not in seen_primary:
            seen_primary.add(low)
            primary.append((low, weight))

    chosen = primary if primary else all_terms
    # Add secondary 2-char CJK bigrams for long compounds (>=4 chars) so partial matches still center
    existing = {t for t, _ in chosen}
    extras: list[tuple[str, float]] = []
    for term, _w in list(chosen):
        if not term.isascii() and len(term) >= 4:
            for i in range(len(term) - 1):
                bg = term[i : i + 2]
                if bg not in existing and not _is_pure_hiragana(bg):
                    existing.add(bg)
                    extras.append((bg, 0.35))
                    if len(extras) >= 12:
                        break
        if len(extras) >= 12:
            break

    return (chosen[:16] + extras)[:24]


def _score_text(text: str, terms: list[tuple[str, float]]) -> float:
    if not text or not terms:
        return 0.0
    low = text.lower()
    score = 0.0
    distinct = 0
    for term, weight in terms:
        pos = low.find(term)
        if pos == -1:
            continue
        # For short ASCII tokens, prefer word-ish boundaries when possible
        if term.isascii() and len(term) <= 3:
            if not re.search(rf"(?<![A-Za-z0-9_]){re.escape(term)}(?![A-Za-z0-9_])", low):
                continue
        distinct += 1
        score += weight
        # Small bonus for additional occurrences (capped)
        extra = low.count(term) - 1
        if extra > 0:
            score += min(extra, 3) * 0.15 * weight
    if distinct > 1:
        # Reward matching multiple distinct query terms in the same unit
        score += 0.45 * (distinct - 1)
    return score


def _is_table_row(line: str) -> bool:
    s = line.strip()
    return s.startswith("|") and s.count("|") >= 2


@dataclass(slots=True)
class _TableBlock:
    heading: str
    header: str
    separator: str
    rows: list[str]


def _extract_tables(lines: list[str]) -> list[_TableBlock]:
    tables: list[_TableBlock] = []
    n = len(lines)
    i = 0
    while i < n:
        if i + 1 < n and _is_table_row(lines[i]) and _TABLE_SEP_RE.match(lines[i + 1]):
            heading = ""
            if i > 0 and _HEADING_RE.match(lines[i - 1]):
                heading = lines[i - 1].strip()
            header = lines[i].strip()
            sep = lines[i + 1].strip()
            rows: list[str] = []
            j = i + 2
            while j < n and _is_table_row(lines[j]):
                rows.append(lines[j].strip())
                j += 1
            if rows:
                tables.append(_TableBlock(heading=heading, header=header, separator=sep, rows=rows))
            i = j
        else:
            i += 1
    return tables


def _truncate_clean(text: str, max_chars: int, *, add_ellipsis: bool = True) -> str:
    text = text.strip()
    if len(text) <= max_chars:
        return text
    if max_chars <= 4:
        return text[:max_chars]
    budget = max_chars - (3 if add_ellipsis else 0)
    cut = text[:budget]
    # Prefer breaking on newline, sentence end, or space in the last 30% of the budget
    min_break = int(budget * 0.7)
    for sep in ("\n", "。", "！", "？", ". ", " "):
        idx = cut.rfind(sep)
        if idx >= min_break:
            cut = cut[: idx + (1 if sep in ("。", "！", "？") else 0)]
            break
    cut = cut.rstrip(" ,;:-")
    return f"{cut}..." if add_ellipsis else cut


def _format_table_snippet(table: _TableBlock, terms: list[tuple[str, float]], max_chars: int) -> str:
    scored_rows = [
        (idx, _score_text(row, terms), row)
        for idx, row in enumerate(table.rows)
    ]
    # Header + separator are always preserved so column names remain clear
    prefix_lines = [table.header, table.separator]
    if table.heading and len(table.heading) + len(table.header) + len(table.separator) + 60 < max_chars:
        prefix_lines.insert(0, table.heading)
    prefix = "\n".join(prefix_lines)
    if len(prefix) + 12 >= max_chars:
        # Extremely wide table header: keep prefix + first best row truncated
        best_row = max(scored_rows, key=lambda x: (x[1], -x[0]))[2]
        return _truncate_clean(f"{prefix}\n{best_row}", max_chars)

    # Pick highest-scoring rows (stable by document order on ties)
    ranked = sorted(scored_rows, key=lambda x: (-x[1], x[0]))
    selected_indices: list[int] = []
    used = len(prefix)

    for idx, _sc, row in ranked:
        addition = 1 + len(row)
        if used + addition <= max_chars - 6:
            selected_indices.append(idx)
            used += addition
        elif not selected_indices:
            # Always include at least one matching row, truncated to budget
            avail = max(24, max_chars - used - 1)
            return f"{prefix}\n{_truncate_clean(row, avail)}"

    selected_indices.sort()
    out_lines = list(prefix_lines)
    prev_idx = -1
    for idx in selected_indices:
        if prev_idx == -1 and idx > 0:
            if sum(len(x) + 1 for x in out_lines) + 4 <= max_chars:
                out_lines.append("...")
        elif prev_idx >= 0 and idx > prev_idx + 1:
            if sum(len(x) + 1 for x in out_lines) + 4 <= max_chars:
                out_lines.append("...")
        out_lines.append(table.rows[idx])
        prev_idx = idx

    if selected_indices and selected_indices[-1] < len(table.rows) - 1:
        if sum(len(x) + 1 for x in out_lines) + 4 <= max_chars:
            out_lines.append("...")

    return "\n".join(out_lines)


def _window_around_matches(text: str, terms: list[tuple[str, float]], max_chars: int) -> str:
    text = text.strip()
    if len(text) <= max_chars:
        return text
    if not terms:
        return _truncate_clean(text, max_chars)

    low = text.lower()
    hits: list[tuple[int, str, float]] = []
    for term, weight in terms:
        start = 0
        count = 0
        while count < 6:
            pos = low.find(term, start)
            if pos == -1:
                break
            hits.append((pos, term, weight))
            start = pos + max(1, len(term))
            count += 1

    if not hits:
        return _truncate_clean(text, max_chars)

    hits.sort(key=lambda x: x[0])
    win_width = max(40, max_chars - 6)  # reserve room for leading/trailing "..."
    best_center = hits[0][0]
    best_score = -1.0
    for pos, _term, _w in hits:
        w_start = max(0, pos - int(win_width * 0.25))
        w_end = w_start + win_width
        seen: set[str] = set()
        sc = 0.0
        for h_pos, h_term, h_w in hits:
            if w_start <= h_pos < w_end:
                if h_term not in seen:
                    seen.add(h_term)
                    sc += h_w
                else:
                    sc += 0.1 * h_w
        if sc > best_score:
            best_score = sc
            best_center = pos

    start = max(0, best_center - int(win_width * 0.25))
    end = min(len(text), start + win_width)
    if end - start < win_width and start > 0:
        start = max(0, end - win_width)

    # Snap start to a clean boundary
    if start > 0:
        snap_limit = min(best_center, start + 28)
        for sep in ("\n", "。", "！", "？", ". ", " "):
            idx = text.find(sep, start, snap_limit)
            if idx != -1:
                start = idx + len(sep)
                break

    # Snap end to a clean boundary
    if end < len(text):
        min_end = max(start + int(win_width * 0.65), best_center + 16)
        chunk_slice = text[start:end]
        for sep in ("\n", "。", "！", "？", ". ", " "):
            idx = chunk_slice.rfind(sep)
            if idx != -1 and start + idx >= min_end:
                end = start + idx + (1 if sep in ("。", "！", "？") else 0)
                break

    snippet = text[start:end].strip()
    if start > 0:
        snippet = "..." + snippet
    if end < len(text):
        snippet = snippet.rstrip(" ,;:-") + "..."
    return snippet


def _split_prose_units(text: str, max_chars: int) -> list[str]:
    units: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        p = para.strip()
        if not p:
            continue
        if len(p) <= int(max_chars * 0.85):
            units.append(p)
            continue
        # Sub-split multi-line paragraphs or long prose into sentences
        lines = [ln.strip() for ln in p.splitlines() if ln.strip()]
        if len(lines) > 1 and max(len(ln) for ln in lines) <= max_chars:
            units.extend(lines)
        else:
            sents = [s.strip() for s in _SENTENCE_SPLIT_RE.split(p) if s.strip()]
            units.extend(sents if len(sents) > 1 else [p])
    return units


def extract_query_snippet(content: str, query: str, max_chars: int = 380) -> str:
    """Extract a concise, query-focused snippet from ``content`` within ``max_chars``.

    - Preserves GFM Markdown table headers + top matching rows when the match is in a table.
    - Centers prose snippets around the highest-scoring sentences/lines for EN and JA queries.
    - Returns the full cleaned content unchanged if it already fits within ``max_chars``.
    """
    cleaned = _MARKER_RE.sub("", (content or "").replace("\r\n", "\n").replace("\r", "\n"))
    cleaned = _BLANK_LINES_RE.sub("\n\n", cleaned).strip()
    if not cleaned or max_chars <= 0:
        return ""
    if len(cleaned) <= max_chars:
        return cleaned

    terms = extract_query_terms(query)
    lines = cleaned.splitlines()
    tables = _extract_tables(lines)

    # Check if a Markdown table contains the strongest match (or dominates the chunk)
    best_table: _TableBlock | None = None
    best_table_score = -1.0
    if tables:
        for tbl in tables:
            row_best = max((_score_text(r, terms) for r in tbl.rows), default=0.0)
            hdr_score = _score_text(f"{tbl.heading} {tbl.header}", terms) * 0.35
            t_score = row_best + hdr_score
            if t_score > best_table_score:
                best_table_score = t_score
                best_table = tbl

    units = _split_prose_units(cleaned, max_chars)
    if not units:
        return _truncate_clean(cleaned, max_chars)

    unit_scores: list[float] = []
    for u in units:
        sc = _score_text(u, terms)
        if _HEADING_RE.match(u) and sc > 0:
            sc *= 0.85  # prefer body sentence over bare heading when both match
        unit_scores.append(sc)

    best_prose_score = max(unit_scores, default=0.0)
    non_empty_lines = [ln for ln in lines if ln.strip()]
    table_line_count = sum(1 for ln in non_empty_lines if _is_table_row(ln) or _TABLE_SEP_RE.match(ln))
    is_table_dominant = bool(non_empty_lines) and (table_line_count / len(non_empty_lines)) >= 0.45

    if best_table is not None and (
        (best_table_score > 0 and best_table_score >= best_prose_score)
        or (best_prose_score == 0 and is_table_dominant)
    ):
        return _format_table_snippet(best_table, terms, max_chars)

    # Pick the best prose unit (or leading unit when there is no lexical overlap, e.g. cross-lingual)
    if best_prose_score > 0:
        peak = max(range(len(units)), key=lambda i: unit_scores[i])
    else:
        peak = 0

    if len(units[peak]) > max_chars:
        return _window_around_matches(units[peak], terms, max_chars)

    # Expand a contiguous window around `peak` within `max_chars`
    lo = peak
    hi = peak
    selected_len = len(units[peak])
    reserve = 8  # room for leading/trailing "..."

    # If peak is a heading, pull following body units first
    if _HEADING_RE.match(units[peak]) and hi + 1 < len(units):
        cand_len = selected_len + 1 + len(units[hi + 1])
        if cand_len <= max_chars - reserve:
            hi += 1
            selected_len = cand_len

    while True:
        expanded = False
        # Prefer whichever adjacent side has higher score (ties favor forward context)
        left_ok = lo > 0 and (selected_len + 1 + len(units[lo - 1]) <= max_chars - reserve)
        right_ok = hi + 1 < len(units) and (selected_len + 1 + len(units[hi + 1]) <= max_chars - reserve)
        if left_ok and right_ok:
            if unit_scores[lo - 1] > unit_scores[hi + 1]:
                lo -= 1
                selected_len += 1 + len(units[lo])
            else:
                hi += 1
                selected_len += 1 + len(units[hi])
            expanded = True
        elif right_ok:
            hi += 1
            selected_len += 1 + len(units[hi])
            expanded = True
        elif left_ok:
            lo -= 1
            selected_len += 1 + len(units[lo])
            expanded = True
        if not expanded:
            break

    snippet = "\n".join(units[lo : hi + 1]).strip()
    if lo > 0:
        snippet = "..." + snippet
    if hi < len(units) - 1:
        snippet = snippet.rstrip(" ,;:-") + "..."
    return snippet
