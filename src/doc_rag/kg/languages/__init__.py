"""TOML-driven per-language Knowledge Graph & FTS rule loader.

Built-in language configs live in `src/doc_rag/kg/languages/<lang>.toml` (e.g. `en.toml`, `ja.toml`).
Users can override existing languages or add new ones by pointing `[indexing].kg_language_rules_dir`
(or `DOC_RAG_KG_LANGUAGE_RULES_DIR`) to a directory containing `<lang>.toml` files.
"""

from __future__ import annotations

import logging
import re
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - Python 3.10 fallback
    import tomli as tomllib

logger = logging.getLogger(__name__)

BUILTIN_LANGUAGES_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True, slots=True)
class ExtractorPattern:
    """Single regex-based entity extractor rule loaded from a language TOML file."""

    name: str
    pattern: re.Pattern[str]
    entity_type: str
    priority: float
    description: str
    reject_regex: re.Pattern[str] | None = None


@dataclass(frozen=True, slots=True)
class LanguageRuleSet:
    """Compiled heuristic KG and FTS rules for a single language."""

    code: str
    name: str
    detect_pattern: re.Pattern[str] | None
    whitespace_delimited: bool
    enable_english_capitalized: bool
    trim_chars: str
    boilerplate_contains: tuple[str, ...]
    generic_table_headers: frozenset[str]
    leading_strip_words: frozenset[str]
    trailing_connectors: frozenset[str]
    stop_entities: frozenset[str]
    fts_stopwords: frozenset[str]
    heading_unwrap: tuple[re.Pattern[str], ...]
    structural_noise: tuple[re.Pattern[str], ...]
    org_patterns: tuple[re.Pattern[str], ...]
    metric_patterns: tuple[re.Pattern[str], ...]
    tech_patterns: tuple[re.Pattern[str], ...]
    acronym_def_patterns: tuple[re.Pattern[str], ...]
    acronym_rev_def_patterns: tuple[re.Pattern[str], ...]
    sentence_split_patterns: tuple[str, ...]
    extractors: tuple[ExtractorPattern, ...]


@dataclass(frozen=True, slots=True)
class MergedLanguageRules:
    """Compiled, merged rule bundle combining one or more `LanguageRuleSet` instances."""

    languages: tuple[str, ...]
    enable_english_capitalized: bool
    trim_chars: str
    boilerplate_contains: tuple[str, ...]
    generic_table_headers: frozenset[str]
    leading_strip_words: frozenset[str]
    trailing_connectors: frozenset[str]
    stop_entities: frozenset[str]
    fts_stopwords: frozenset[str]
    heading_unwrap: tuple[re.Pattern[str], ...]
    structural_noise: tuple[re.Pattern[str], ...]
    org_patterns: tuple[re.Pattern[str], ...]
    metric_patterns: tuple[re.Pattern[str], ...]
    tech_patterns: tuple[re.Pattern[str], ...]
    acronym_def_patterns: tuple[re.Pattern[str], ...]
    acronym_rev_def_patterns: tuple[re.Pattern[str], ...]
    sentence_split_re: re.Pattern[str]
    extractors: tuple[ExtractorPattern, ...]


def _normalize_rules_dir(rules_dir: Path | str | None) -> str:
    if not rules_dir:
        return ""
    p = Path(rules_dir).expanduser().resolve()
    return str(p) if p.is_dir() else ""


def _compile_list(raw: Any, *, flags: int = 0) -> tuple[re.Pattern[str], ...]:
    compiled: list[re.Pattern[str]] = []
    if not isinstance(raw, list):
        return ()
    for item in raw:
        if isinstance(item, str) and item:
            compiled.append(re.compile(item, flags))
    return tuple(compiled)


def _lower_frozenset(raw: Any) -> frozenset[str]:
    if not isinstance(raw, list):
        return frozenset()
    return frozenset(str(x).strip().lower() for x in raw if str(x).strip())


def _parse_language_toml(toml_path: Path) -> LanguageRuleSet:
    with toml_path.open("rb") as f:
        data: dict[str, Any] = tomllib.load(f)

    code = str(data.get("code") or toml_path.stem).strip().lower()
    name = str(data.get("name") or code).strip()

    script_cfg = data.get("script") or {}
    detect_raw = str(script_cfg.get("detect_pattern") or "").strip()
    detect_pat = re.compile(detect_raw) if detect_raw else None
    whitespace_delimited = bool(script_cfg.get("whitespace_delimited", True))
    enable_en_cap = bool(script_cfg.get("enable_english_capitalized", False))

    lists_cfg = data.get("lists") or {}
    trim_chars = str(lists_cfg.get("trim_chars") or "")
    boilerplate = tuple(
        str(x).strip().lower()
        for x in (lists_cfg.get("boilerplate_contains") or [])
        if str(x).strip()
    )

    pat_cfg = data.get("patterns") or {}
    sentence_splits = tuple(
        str(x) for x in (pat_cfg.get("sentence_split_patterns") or []) if str(x)
    )

    extractors: list[ExtractorPattern] = []
    for idx, ex in enumerate(data.get("extractors") or []):
        if not isinstance(ex, dict) or not ex.get("pattern"):
            continue
        flags = re.IGNORECASE if ex.get("ignore_case") else 0
        reject_raw = str(ex.get("reject_regex") or "").strip()
        extractors.append(
            ExtractorPattern(
                name=str(ex.get("name") or f"{code}_ext_{idx}"),
                pattern=re.compile(str(ex["pattern"]), flags),
                entity_type=str(ex.get("entity_type") or "CONCEPT").strip().upper(),
                priority=float(ex.get("priority", 2.0)),
                description=str(ex.get("description") or f"{name} extracted term"),
                reject_regex=re.compile(reject_raw) if reject_raw else None,
            )
        )

    return LanguageRuleSet(
        code=code,
        name=name,
        detect_pattern=detect_pat,
        whitespace_delimited=whitespace_delimited,
        enable_english_capitalized=enable_en_cap,
        trim_chars=trim_chars,
        boilerplate_contains=boilerplate,
        generic_table_headers=_lower_frozenset(lists_cfg.get("generic_table_headers")),
        leading_strip_words=_lower_frozenset(lists_cfg.get("leading_strip_words")),
        trailing_connectors=_lower_frozenset(lists_cfg.get("trailing_connectors")),
        stop_entities=_lower_frozenset(lists_cfg.get("stop_entities")),
        fts_stopwords=_lower_frozenset(lists_cfg.get("fts_stopwords")),
        heading_unwrap=_compile_list(pat_cfg.get("heading_unwrap"), flags=re.IGNORECASE),
        structural_noise=_compile_list(pat_cfg.get("structural_noise"), flags=re.IGNORECASE),
        org_patterns=_compile_list(pat_cfg.get("org_patterns"), flags=re.IGNORECASE),
        metric_patterns=_compile_list(pat_cfg.get("metric_patterns"), flags=re.IGNORECASE),
        tech_patterns=_compile_list(pat_cfg.get("tech_patterns"), flags=0),
        acronym_def_patterns=_compile_list(pat_cfg.get("acronym_def_patterns"), flags=0),
        acronym_rev_def_patterns=_compile_list(pat_cfg.get("acronym_rev_def_patterns"), flags=0),
        sentence_split_patterns=sentence_splits,
        extractors=tuple(extractors),
    )


@lru_cache(maxsize=64)
def _discover_language_files(custom_dir_str: str = "") -> dict[str, Path]:
    """Map language code -> TOML path (custom directory overrides built-in files)."""
    mapping: dict[str, Path] = {}
    if BUILTIN_LANGUAGES_DIR.is_dir():
        for p in sorted(BUILTIN_LANGUAGES_DIR.glob("*.toml")):
            mapping[p.stem.lower()] = p
    if custom_dir_str:
        cdir = Path(custom_dir_str)
        if cdir.is_dir():
            for p in sorted(cdir.glob("*.toml")):
                mapping[p.stem.lower()] = p
    return mapping


def list_available_languages(rules_dir: Path | str | None = None) -> list[str]:
    """List available language codes (built-in + optional custom rules directory)."""
    return sorted(_discover_language_files(_normalize_rules_dir(rules_dir)).keys())


@lru_cache(maxsize=64)
def _load_rule_cached(code_or_path: str, custom_dir_str: str = "") -> LanguageRuleSet:
    candidate_path = Path(code_or_path).expanduser()
    if candidate_path.suffix.lower() == ".toml" and candidate_path.is_file():
        return _parse_language_toml(candidate_path.resolve())
    code = code_or_path.strip().lower()
    files = _discover_language_files(custom_dir_str)
    if code not in files:
        raise FileNotFoundError(
            f"Unknown KG language rule '{code_or_path}'. Available: {sorted(files.keys())}"
        )
    return _parse_language_toml(files[code])


def load_language_rule(
    code_or_path: str,
    rules_dir: Path | str | None = None,
) -> LanguageRuleSet:
    """Load and compile a single language rule TOML by code (e.g. `'ja'`) or file path."""
    return _load_rule_cached(code_or_path.strip(), _normalize_rules_dir(rules_dir))


@lru_cache(maxsize=64)
def _merge_rules_cached(codes: tuple[str, ...], custom_dir_str: str = "") -> MergedLanguageRules:
    rulesets: list[LanguageRuleSet] = []
    seen_codes: set[str] = set()
    for code in codes:
        try:
            rs = _load_rule_cached(code, custom_dir_str)
        except FileNotFoundError:
            logger.warning("Skipping unknown KG language config '%s'", code)
            continue
        if rs.code not in seen_codes:
            seen_codes.add(rs.code)
            rulesets.append(rs)

    if not rulesets:
        rulesets.append(_load_rule_cached("en", custom_dir_str))

    trim_chars = "".join(dict.fromkeys("".join(rs.trim_chars for rs in rulesets)))
    boilerplate = tuple(dict.fromkeys(b for rs in rulesets for b in rs.boilerplate_contains))
    sent_parts = list(dict.fromkeys(p for rs in rulesets for p in rs.sentence_split_patterns))
    if not sent_parts:
        sent_parts = [r"(?<=[.!?])\s+", r"\n{2,}"]
    sentence_split_re = re.compile("|".join(sent_parts))

    return MergedLanguageRules(
        languages=tuple(rs.code for rs in rulesets),
        enable_english_capitalized=any(rs.enable_english_capitalized for rs in rulesets),
        trim_chars=trim_chars,
        boilerplate_contains=boilerplate,
        generic_table_headers=frozenset().union(*(rs.generic_table_headers for rs in rulesets)),
        leading_strip_words=frozenset().union(*(rs.leading_strip_words for rs in rulesets)),
        trailing_connectors=frozenset().union(*(rs.trailing_connectors for rs in rulesets)),
        stop_entities=frozenset().union(*(rs.stop_entities for rs in rulesets)),
        fts_stopwords=frozenset().union(*(rs.fts_stopwords for rs in rulesets)),
        heading_unwrap=tuple(p for rs in rulesets for p in rs.heading_unwrap),
        structural_noise=tuple(p for rs in rulesets for p in rs.structural_noise),
        org_patterns=tuple(p for rs in rulesets for p in rs.org_patterns),
        metric_patterns=tuple(p for rs in rulesets for p in rs.metric_patterns),
        tech_patterns=tuple(p for rs in rulesets for p in rs.tech_patterns),
        acronym_def_patterns=tuple(p for rs in rulesets for p in rs.acronym_def_patterns),
        acronym_rev_def_patterns=tuple(p for rs in rulesets for p in rs.acronym_rev_def_patterns),
        sentence_split_re=sentence_split_re,
        extractors=tuple(ex for rs in rulesets for ex in rs.extractors),
    )


def get_merged_language_rules(
    languages: Sequence[str],
    rules_dir: Path | str | None = None,
) -> MergedLanguageRules:
    """Load and merge multiple language rule TOMLs (cached)."""
    custom_dir = _normalize_rules_dir(rules_dir)
    codes = tuple(c.strip() for c in languages if c and c.strip())
    if not codes:
        codes = ("en",)
    return _merge_rules_cached(codes, custom_dir)


def resolve_language_rules_for_text(
    text: str,
    languages: Sequence[str] | None = None,
    rules_dir: Path | str | None = None,
) -> MergedLanguageRules:
    """Resolve and merge language rules for `text`.

    When `languages` is None, empty, or contains `"auto"`, English (`en`) is always included
    as the base rule set (for Latin acronyms, standards, and tech identifiers) and any other
    installed/custom language whose `detect_pattern` matches `text` (such as `ja` for Japanese
    Kana) is automatically activated and merged.
    """
    custom_dir = _normalize_rules_dir(rules_dir)
    req = [c.strip() for c in (languages or ("auto",)) if c and c.strip()]
    if not req:
        req = ["auto"]

    has_auto = any(c.lower() == "auto" for c in req)
    explicit = [c for c in req if c.lower() != "auto"]

    if not has_auto:
        return _merge_rules_cached(tuple(explicit), custom_dir)

    selected: list[str] = []
    if "en" not in [c.lower() for c in explicit]:
        selected.append("en")
    selected.extend(explicit)

    selected_low = {c.lower() for c in selected}
    for code in _discover_language_files(custom_dir):
        if code in selected_low:
            continue
        rs = _load_rule_cached(code, custom_dir)
        if rs.detect_pattern is not None and rs.detect_pattern.search(text):
            selected.append(code)
            selected_low.add(code)

    return _merge_rules_cached(tuple(selected), custom_dir)


def get_all_fts_stopwords(rules_dir: Path | str | None = None) -> frozenset[str]:
    """Return the union of FTS stopwords across all available language configs."""
    custom_dir = _normalize_rules_dir(rules_dir)
    codes = tuple(_discover_language_files(custom_dir).keys())
    if not codes:
        return frozenset()
    return _merge_rules_cached(codes, custom_dir).fts_stopwords


def clear_language_rule_cache() -> None:
    """Clear internal TOML rule caches (useful in tests or after editing custom TOML files)."""
    _discover_language_files.cache_clear()
    _load_rule_cached.cache_clear()
    _merge_rules_cached.cache_clear()


__all__ = [
    "BUILTIN_LANGUAGES_DIR",
    "ExtractorPattern",
    "LanguageRuleSet",
    "MergedLanguageRules",
    "clear_language_rule_cache",
    "get_all_fts_stopwords",
    "get_merged_language_rules",
    "list_available_languages",
    "load_language_rule",
    "resolve_language_rules_for_text",
]
