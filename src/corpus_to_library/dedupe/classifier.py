"""Pass 2: Modular, inspectable pairwise edge classification for candidate pairs."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import polars as pl
from rapidfuzz import fuzz

from corpus_to_library.dedupe.preprocessing import extract_surnames, normalize_text

TRUE_DUP = "TRUE_DUP"
CHAPTER_GROUP = "CHAPTER_GROUP"
DIFF_EDITION = "DIFF_EDITION"
NON_MATCH = "NON_MATCH"

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "the", "of", "on", "in", "to", "for", "with", "by", "from",
        "de", "del", "la", "el", "los", "las", "y", "en", "un", "una", "sobre",
        "der", "die", "das", "und", "zu", "zur", "zum", "von", "im", "in",
        "le", "du", "des", "et", "sur",
    }
)

_EDITION_OR_PART_TOKENS = frozenset(
    {
        "completas", "complete", "selected", "edition", "edicion", "ed", "bilingue",
        "bilingual", "part", "parte", "vol", "volume", "tomo", "tome", "band",
        "series", "works", "obras",
    }
)

_VOLUME_RE = re.compile(
    r"\b(?:vol(?:ume|\.?)|tomo|tome|band|bd\.?)\s*"
    r"([ivxlcdm]+|\d+|primero|segundo|tercero|cuarto|quinto|sexto|first|second|third|fourth|fifth)\b",
    flags=re.IGNORECASE,
)
_TRAILING_ROMAN_RE = re.compile(r"(?:^|[\s\-_])([ivx]{1,5})$", flags=re.IGNORECASE)

_CHAPTER_STRONG_RE = re.compile(
    r"(?:"
    r"----_\("
    r"|\b(?:chapter|chap|ch|kapitel|capitulo|paragraph|paragrafo|section|sec|"
    r"subdivision|schriftenverzeichnis|preliminary conception|doctrine of being|"
    r"doctrine of essence|book\s+(?:one|two|three|four|five|six|seven|eight|nine|ten)|"
    r"book(?:one|two|three)|appendix|anhang|glossary|glossar|register)\b"
    r")",
    flags=re.IGNORECASE,
)

_CHAPTER_PDF_PART_RE = re.compile(
    r"(?:----|[,\-_]\s*|\()"
    r"(?:foreword|preface|introduction|einleitung|vorwort|afterword|nachwort|"
    r"index|bibliography|bibliografia|glossaryoftranslatedt|thirdsubdivision)",
    flags=re.IGNORECASE,
)

_TRAILING_SECTION_NUM_RE = re.compile(r"^(.+?)\s+(\d{1,3})$")
_COPY_SUFFIX_RE = re.compile(r"(?:\s*\(\d+\)|\s+copy\b|\bcopy of\s+)", flags=re.IGNORECASE)

_ORDINAL_MAP = {
    "1": 1, "1st": 1, "1a": 1, "first": 1, "primera": 1, "primero": 1, "i": 1,
    "2": 2, "2nd": 2, "2a": 2, "second": 2, "segunda": 2, "segundo": 2, "ii": 2,
    "3": 3, "3rd": 3, "3a": 3, "third": 3, "tercera": 3, "tercero": 3, "iii": 3,
    "4": 4, "4th": 4, "4a": 4, "fourth": 4, "cuarta": 4, "cuarto": 4, "iv": 4,
    "5": 5, "5th": 5, "5a": 5, "fifth": 5, "quinta": 5, "quinto": 5, "v": 5,
    "6": 6, "6th": 6, "6a": 6, "sixth": 6, "sexta": 6, "sexto": 6, "vi": 6,
    "7": 7, "7th": 7, "7a": 7, "seventh": 7, "septima": 7, "vii": 7,
    "8": 8, "8th": 8, "8a": 8, "eighth": 8, "octava": 8, "viii": 8,
    "9": 9, "9th": 9, "9a": 9, "ninth": 9, "novena": 9, "ix": 9,
    "10": 10, "10th": 10, "10a": 10, "tenth": 10, "decima": 10, "x": 10,
    "11": 11, "xi": 11, "12": 12, "xii": 12,
}

_LANG_MARKERS = {
    "es": re.compile(r"\((?:espanol|spanish|castellano)\)", flags=re.IGNORECASE),
    "en": re.compile(r"\((?:english|ingles)\)", flags=re.IGNORECASE),
    "de": re.compile(r"\((?:german|aleman|deutsch)\)", flags=re.IGNORECASE),
    "fr": re.compile(r"\((?:french|frances|francais)\)", flags=re.IGNORECASE),
    "it": re.compile(r"\((?:italian|italiano)\)", flags=re.IGNORECASE),
}


@dataclass(frozen=True)
class EdgeDecision:
    """Result of classifying a candidate document pair."""

    edge_label: str
    fired_rule: str
    detail: str


def _parse_roman_or_int(token: str | None) -> int | None:
    if not token:
        return None
    tok = normalize_text(token)
    if tok in _ORDINAL_MAP:
        return _ORDINAL_MAP[tok]
    if tok.isdigit():
        return int(tok)
    roman_vals = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100}
    if all(ch in roman_vals for ch in tok):
        total = 0
        prev = 0
        for ch in reversed(tok):
            val = roman_vals[ch]
            total = total - val if val < prev else total + val
            prev = val
        return total if total > 0 else None
    return None


def extract_volume_number(doc: dict[str, Any]) -> int | None:
    """Extract an explicit volume/tomo number from metadata or filename."""
    vol_val = _parse_roman_or_int(doc.get("volume"))
    if vol_val is not None:
        return vol_val

    for field in ("subtitle", "title"):
        raw = doc.get(field)
        if raw:
            m = _VOLUME_RE.search(normalize_text(raw))
            if m:
                parsed = _parse_roman_or_int(m.group(1))
                if parsed is not None:
                    return parsed

    pdf_name = doc.get("pdf_name") or ""
    stem = re.sub(r"\.pdf$", "", pdf_name, flags=re.IGNORECASE)
    # Strip trailing copy markers and publication years like " (1)" or " (1945)"
    stem_clean = _COPY_SUFFIX_RE.sub(" ", stem)
    stem_clean = re.sub(r"\(\d{4}\)", " ", stem_clean).strip()
    m_pdf = _VOLUME_RE.search(normalize_text(stem_clean))
    if m_pdf:
        parsed = _parse_roman_or_int(m_pdf.group(1))
        if parsed is not None:
            return parsed

    # Trailing Roman numeral in filename (e.g., "16 La-ciudad-de-Dios-I.pdf")
    m_rom = _TRAILING_ROMAN_RE.search(stem_clean)
    if m_rom:
        parsed = _parse_roman_or_int(m_rom.group(1))
        if parsed is not None and 1 <= parsed <= 25:
            return parsed
    return None


def _surnames_overlap(set_a: set[str], set_b: set[str]) -> bool:
    """Return True if two surname sets share an exact or close fuzzy surname."""
    if set_a & set_b:
        return True
    for sa in set_a:
        for sb in set_b:
            if len(sa) >= 4 and len(sb) >= 4 and fuzz.ratio(sa, sb) >= 85:
                return True
    return False


def _titles_compatible(norm_title_a: str, norm_title_b: str) -> tuple[bool, str]:
    """Check whether two normalized titles refer to the same underlying work."""
    if norm_title_a == norm_title_b:
        return True, "exact_title"

    toks_a = [t for t in norm_title_a.split() if t not in _STOPWORDS]
    toks_b = [t for t in norm_title_b.split() if t not in _STOPWORDS]
    if not toks_a or not toks_b:
        return False, "empty_significant_tokens"

    def unmatched(src: list[str], ref: list[str]) -> list[str]:
        out: list[str] = []
        for t in src:
            if t in ref:
                continue
            if any(len(t) >= 4 and len(r) >= 4 and fuzz.ratio(t, r) >= 82 for r in ref):
                continue
            out.append(t)
        return out

    diff_a = [t for t in unmatched(toks_a, toks_b) if t not in _EDITION_OR_PART_TOKENS]
    diff_b = [t for t in unmatched(toks_b, toks_a) if t not in _EDITION_OR_PART_TOKENS]

    # If both sides have distinct non-edition content tokens (e.g., Pure vs Practical), reject.
    if diff_a and diff_b:
        return False, f"divergent_tokens({','.join(diff_a[:3])} vs {','.join(diff_b[:3])})"

    # If one side is a subset of the other, ensure similarity is reasonable.
    if fuzz.token_set_ratio(norm_title_a, norm_title_b) >= 80 and (
        fuzz.ratio(norm_title_a, norm_title_b) >= 50 or min(len(toks_a), len(toks_b)) >= 1
    ):
        # Reject single-word author titles matching longer distinct works unless short form.
        extra = diff_a or diff_b
        if len(extra) >= 2 and min(len(toks_a), len(toks_b)) == 1:
            return False, f"subset_length_mismatch({','.join(extra[:3])})"
        return True, "compatible_title_variant"

    return False, "low_title_similarity"


def _is_benign_subtitle(norm_sub: str) -> bool:
    if not norm_sub:
        return True
    if norm_sub in {"edicion bilingue", "bilingual edition"}:
        return True
    if _CHAPTER_STRONG_RE.search(norm_sub) or _VOLUME_RE.search(norm_sub):
        return True
    return False


def _is_chapter_doc(doc: dict[str, Any]) -> str | None:
    """Return a reason string if a single document shows chapter/section markers."""
    doc_type = (doc.get("document_type") or "").lower()
    if "chapter" in doc_type:
        return "document_type_chapter"

    pdf_name = doc.get("pdf_name") or ""
    norm_sub = doc.get("norm_subtitle") or normalize_text(doc.get("subtitle"))
    norm_title = doc.get("norm_title") or normalize_text(doc.get("title"))

    if "----_" in pdf_name or "---- (" in pdf_name or "----(" in pdf_name:
        return "pdf_publisher_chapter_separator"

    for field_name, val in (("title", norm_title), ("subtitle", norm_sub), ("pdf_name", normalize_text(pdf_name))):
        if val and _CHAPTER_STRONG_RE.search(val):
            return f"{field_name}_chapter_keyword"

    if _CHAPTER_PDF_PART_RE.search(pdf_name):
        return "pdf_section_keyword"

    return None


def _pair_has_numbered_pdf_chapters(doc_a: dict[str, Any], doc_b: dict[str, Any]) -> bool:
    """Detect sibling chapter files like ``Stuart Locke 1.pdf`` vs ``Stuart Locke 10.pdf``."""
    def stem_and_num(pdf_name: str | None) -> tuple[str, int] | None:
        if not pdf_name:
            return None
        stem = re.sub(r"\.pdf$", "", pdf_name, flags=re.IGNORECASE).strip()
        if _COPY_SUFFIX_RE.search(stem):
            return None
        m = _TRAILING_SECTION_NUM_RE.match(stem)
        if not m:
            return None
        num = int(m.group(2))
        if 1400 <= num <= 2099:
            return None
        return normalize_text(m.group(1)), num

    sa = stem_and_num(doc_a.get("pdf_name"))
    sb = stem_and_num(doc_b.get("pdf_name"))
    if sa and sb and sa[0] == sb[0] and sa[1] != sb[1]:
        return True
    return False


def _normalize_edition(edition: str | None) -> tuple[str | None, int | None]:
    """Return ``(normalized_edition_str, edition_number_if_parsed)``."""
    norm_ed = normalize_text(edition)
    if not norm_ed:
        return None, None
    tokens = norm_ed.split()
    for tok in tokens:
        if tok in _ORDINAL_MAP:
            return norm_ed, _ORDINAL_MAP[tok]
    if tokens[0].isdigit():
        return norm_ed, int(tokens[0])
    return norm_ed, None


def _detect_language(doc: dict[str, Any]) -> str | None:
    """Infer reliable language tag from VLM language field or explicit filename/edition markers."""
    lang = doc.get("language")
    if lang and str(lang).strip():
        return normalize_text(str(lang))[:2]
    text_probe = " ".join(
        str(doc.get(k) or "") for k in ("pdf_name", "edition", "subtitle")
    )
    for code, pattern in _LANG_MARKERS.items():
        if pattern.search(text_probe):
            return code
    return None


def classify_pair(doc_a: dict[str, Any], doc_b: dict[str, Any]) -> EdgeDecision:
    """Classify a candidate pair ``(doc_a, doc_b)`` using modular metadata & filename rules."""
    # Rule 1: Never match documents with missing/empty titles.
    nt_a = doc_a.get("norm_title") or normalize_text(doc_a.get("title"))
    nt_b = doc_b.get("norm_title") or normalize_text(doc_b.get("title"))
    if not nt_a or not nt_b:
        return EdgeDecision(NON_MATCH, "missing_title", "One or both titles are empty")

    # Rule 2: Conflicting contributors (authors, falling back to editors when authors empty).
    auth_a = extract_surnames(doc_a.get("authors"))
    auth_b = extract_surnames(doc_b.get("authors"))
    ed_a = extract_surnames(doc_a.get("editors"))
    ed_b = extract_surnames(doc_b.get("editors"))
    contrib_a = auth_a if auth_a else ed_a
    contrib_b = auth_b if auth_b else ed_b
    if contrib_a and contrib_b and not _surnames_overlap(contrib_a, contrib_b):
        return EdgeDecision(
            NON_MATCH,
            "conflicting_contributors",
            f"{sorted(contrib_a)} vs {sorted(contrib_b)}",
        )

    # Rule 3: Conflicting volume/tomo numbers across multi-volume works.
    vol_a = extract_volume_number(doc_a)
    vol_b = extract_volume_number(doc_b)
    if vol_a is not None and vol_b is not None and vol_a != vol_b:
        return EdgeDecision(
            NON_MATCH, "conflicting_volume", f"vol {vol_a} vs vol {vol_b}"
        )

    # Rule 4: Distinct titles or conflicting non-chapter subtitles.
    titles_ok, title_reason = _titles_compatible(nt_a, nt_b)
    if not titles_ok:
        return EdgeDecision(NON_MATCH, "distinct_titles", title_reason)

    ns_a = doc_a.get("norm_subtitle") or normalize_text(doc_a.get("subtitle"))
    ns_b = doc_b.get("norm_subtitle") or normalize_text(doc_b.get("subtitle"))
    if (
        ns_a
        and ns_b
        and not _is_benign_subtitle(ns_a)
        and not _is_benign_subtitle(ns_b)
        and fuzz.token_set_ratio(ns_a, ns_b) < 55
    ):
        return EdgeDecision(
            NON_MATCH, "conflicting_subtitle", f"{ns_a!r} vs {ns_b!r}"
        )

    # Rule 5: Chapter / part / section detection.
    chap_a = _is_chapter_doc(doc_a)
    chap_b = _is_chapter_doc(doc_b)
    if chap_a or chap_b:
        reason = f"a:{chap_a or '-'}, b:{chap_b or '-'}"
        return EdgeDecision(CHAPTER_GROUP, "chapter_pattern", reason)
    if _pair_has_numbered_pdf_chapters(doc_a, doc_b):
        return EdgeDecision(
            CHAPTER_GROUP,
            "numbered_pdf_chapters",
            f"{doc_a.get('pdf_name')} vs {doc_b.get('pdf_name')}",
        )

    # Rule 6: Different editions, years, translators, or languages.
    ed_str_a, ed_num_a = _normalize_edition(doc_a.get("edition"))
    ed_str_b, ed_num_b = _normalize_edition(doc_b.get("edition"))
    if ed_str_a and ed_str_b:
        if ed_num_a is not None and ed_num_b is not None:
            if ed_num_a != ed_num_b:
                return EdgeDecision(
                    DIFF_EDITION,
                    "conflicting_edition",
                    f"{doc_a.get('edition')!r} vs {doc_b.get('edition')!r}",
                )
        elif ed_str_a != ed_str_b and fuzz.token_set_ratio(ed_str_a, ed_str_b) < 80:
            return EdgeDecision(
                DIFF_EDITION,
                "conflicting_edition",
                f"{doc_a.get('edition')!r} vs {doc_b.get('edition')!r}",
            )
    elif (ed_num_a is not None and ed_num_a >= 2 and ed_str_b is None) or (
        ed_num_b is not None and ed_num_b >= 2 and ed_str_a is None
    ):
        return EdgeDecision(
            DIFF_EDITION,
            "one_sided_later_edition",
            f"{doc_a.get('edition')!r} vs {doc_b.get('edition')!r}",
        )

    yr_a = doc_a.get("publication_year")
    yr_b = doc_b.get("publication_year")
    if yr_a is not None and yr_b is not None and abs(int(yr_a) - int(yr_b)) > 1:
        return EdgeDecision(
            DIFF_EDITION, "conflicting_year", f"{yr_a} vs {yr_b}"
        )

    tr_a = extract_surnames(doc_a.get("translators"))
    tr_b = extract_surnames(doc_b.get("translators"))
    if tr_a and tr_b and not _surnames_overlap(tr_a, tr_b):
        return EdgeDecision(
            DIFF_EDITION,
            "conflicting_translators",
            f"{sorted(tr_a)} vs {sorted(tr_b)}",
        )
    if bool(tr_a) != bool(tr_b):
        if (yr_a != yr_b) or (ed_str_a != ed_str_b) or (ns_a != ns_b):
            return EdgeDecision(
                DIFF_EDITION,
                "one_sided_translator",
                f"{sorted(tr_a)} vs {sorted(tr_b)}",
            )

    lang_a = _detect_language(doc_a)
    lang_b = _detect_language(doc_b)
    if lang_a and lang_b and lang_a != lang_b:
        return EdgeDecision(
            DIFF_EDITION, "conflicting_language", f"{lang_a} vs {lang_b}"
        )

    # Rule 7: Otherwise consistent -> TRUE_DUP.
    return EdgeDecision(TRUE_DUP, "metadata_consistent", title_reason)


def classify_candidate_pairs(
    df: pl.DataFrame, pairs_df: pl.DataFrame
) -> pl.DataFrame:
    """Classify all candidate ``(src, dst)`` pairs using VLM metadata & filename rules."""
    if pairs_df.height == 0:
        return pairs_df.with_columns(
            pl.lit(None, dtype=pl.String).alias("edge_label"),
            pl.lit(None, dtype=pl.String).alias("fired_rule"),
            pl.lit(None, dtype=pl.String).alias("rule_detail"),
        )

    doc_lookup = {row["document_id"]: row for row in df.to_dicts()}
    labels: list[str] = []
    rules: list[str] = []
    details: list[str] = []

    for src, dst in pairs_df.select("src", "dst").iter_rows():
        decision = classify_pair(doc_lookup[src], doc_lookup[dst])
        labels.append(decision.edge_label)
        rules.append(decision.fired_rule)
        details.append(decision.detail)

    return pairs_df.with_columns(
        pl.Series("edge_label", labels, dtype=pl.String),
        pl.Series("fired_rule", rules, dtype=pl.String),
        pl.Series("rule_detail", details, dtype=pl.String),
    )
