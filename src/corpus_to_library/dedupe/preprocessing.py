"""Metadata loading, normalization, and corpus summary statistics."""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Iterable

import polars as pl

_PUNCT_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)
_SPACE_RE = re.compile(r"\s+")

_NAME_SUFFIXES = frozenset(
    {"jr", "sr", "ii", "iii", "iv", "ofm", "sj", "op", "osb", "ed", "eds", "trans"}
)
_NAME_PREFIXES = frozenset(
    {"fr", "sr", "st", "san", "saint", "prof", "dr", "rev"}
)


def normalize_text(text: str | None) -> str:
    """Normalize a metadata string for matching and blocking.

    Applies NFKD Unicode normalization with combining-diacritic stripping,
    German sharp-s expansion, lowercasing, punctuation removal, and
    whitespace collapsing. Returns ``""`` for ``None`` or empty inputs.
    """
    if text is None:
        return ""
    s = str(text)
    if not s:
        return ""
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.replace("ß", "ss").replace("ẞ", "ss")
    s = s.lower()
    s = _PUNCT_RE.sub(" ", s)
    s = _SPACE_RE.sub(" ", s).strip()
    return s


def normalize_name_list(names: Iterable[str] | None) -> list[str]:
    """Normalize a list of contributor names, dropping empty entries."""
    if not names:
        return []
    out: list[str] = []
    for name in names:
        normed = normalize_text(name)
        if normed:
            out.append(normed)
    return out


def _single_surname(raw_name: str) -> str:
    """Extract a normalized surname token from a single contributor string."""
    if not raw_name:
        return ""
    if "," in raw_name:
        before, after = raw_name.split(",", 1)
        after_tokens = normalize_text(after).split()
        # Handle "Last, First" while ignoring trailing order suffixes like ", O. F. M."
        if after_tokens and not all(tok in _NAME_SUFFIXES or len(tok) == 1 for tok in after_tokens):
            before_tokens = [t for t in normalize_text(before).split() if t not in _NAME_PREFIXES]
            if before_tokens:
                return before_tokens[-1]

    tokens = [
        t for t in normalize_text(raw_name).split()
        if t not in _NAME_SUFFIXES and t not in _NAME_PREFIXES and len(t) > 1
    ]
    if not tokens:
        tokens = [
            t for t in normalize_text(raw_name).split()
            if t not in _NAME_SUFFIXES and t not in _NAME_PREFIXES
        ]
    if not tokens:
        return ""
    return tokens[-1]


def extract_surnames(names: Iterable[str] | None) -> set[str]:
    """Extract normalized surname tokens from a list of contributor names."""
    if not names:
        return set()
    surnames: set[str] = set()
    for name in names:
        surname = _single_surname(str(name))
        if surname:
            surnames.add(surname)
    return surnames


def compute_completeness_score(row: dict[str, Any]) -> int:
    """Count populated bibliographic metadata fields for deterministic tie-breaking."""
    scalar_fields = (
        "title",
        "subtitle",
        "publication_year",
        "publisher",
        "publication_place",
        "edition",
        "document_type",
        "venue",
        "volume",
        "issue_number",
        "language",
    )
    list_fields = ("authors", "editors", "translators")
    score = 0
    for field in scalar_fields:
        val = row.get(field)
        if val is not None and str(val).strip() != "":
            score += 1
    for field in list_fields:
        val = row.get(field)
        if val is not None and len(val) > 0:
            score += 1
    return score


def build_metadata_frame(df: pl.DataFrame) -> pl.DataFrame:
    """Add normalized text fields and completeness scores to the corpus DataFrame.

    Documents with null or empty normalized titles receive ``norm_title = ""``
    and ``norm_text = ""`` so they cannot collide into a single blocking or
    similarity bucket.
    """
    required = {"document_id", "title", "pdf_name"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required metadata columns: {sorted(missing)}")

    # Ensure optional columns exist cleanly even when testing minimal fixtures.
    defaults: list[pl.Expr] = []
    for col_name in ("subtitle", "edition", "document_type", "language", "publisher", "publication_place", "venue", "volume", "issue_number"):
        if col_name not in df.columns:
            defaults.append(pl.lit(None, dtype=pl.String).alias(col_name))
    if "publication_year" not in df.columns:
        defaults.append(pl.lit(None, dtype=pl.Int64).alias("publication_year"))
    for list_col in ("authors", "editors", "translators"):
        if list_col not in df.columns:
            defaults.append(pl.lit([], dtype=pl.List(pl.String)).alias(list_col))
    if defaults:
        df = df.with_columns(defaults)

    rows = df.to_dicts()
    norm_titles: list[str] = []
    norm_subtitles: list[str] = []
    norm_authors_list: list[str] = []
    norm_editors_list: list[str] = []
    norm_translators_list: list[str] = []
    norm_texts: list[str] = []
    completeness_scores: list[int] = []

    for row in rows:
        nt = normalize_text(row.get("title"))
        ns = normalize_text(row.get("subtitle"))
        na = " ".join(normalize_name_list(row.get("authors")))
        ne = " ".join(normalize_name_list(row.get("editors")))
        ntr = " ".join(normalize_name_list(row.get("translators")))

        if not nt:
            # Never allow null/empty titles to collide on author/subtitle strings.
            combined = ""
        else:
            primary_contrib = na if na else ne
            parts = [p for p in (nt, ns, primary_contrib) if p]
            combined = " ".join(parts)

        norm_titles.append(nt)
        norm_subtitles.append(ns)
        norm_authors_list.append(na)
        norm_editors_list.append(ne)
        norm_translators_list.append(ntr)
        norm_texts.append(combined)
        completeness_scores.append(compute_completeness_score(row))

    return df.with_columns(
        pl.Series("norm_title", norm_titles, dtype=pl.String),
        pl.Series("norm_subtitle", norm_subtitles, dtype=pl.String),
        pl.Series("norm_authors", norm_authors_list, dtype=pl.String),
        pl.Series("norm_editors", norm_editors_list, dtype=pl.String),
        pl.Series("norm_translators", norm_translators_list, dtype=pl.String),
        pl.Series("norm_text", norm_texts, dtype=pl.String),
        pl.Series("completeness_score", completeness_scores, dtype=pl.Int64),
    )


def print_corpus_summary(df: pl.DataFrame) -> dict[str, Any]:
    """Print schema, row count, and per-column null/empty rates for a Parquet DataFrame."""
    n_rows = df.height
    print(f"=== Metadata Parquet Summary (rows={n_rows:,}, cols={df.width}) ===")
    col_stats: list[dict[str, Any]] = []
    for name, dtype in df.schema.items():
        null_count = int(df[name].null_count())
        empty_count = 0
        if dtype == pl.List(pl.String):
            empty_count = int(df.filter(pl.col(name).list.len() == 0).height)
        elif dtype == pl.String:
            empty_count = int(df.filter(pl.col(name).str.strip_chars() == "").height)
        null_pct = (null_count / n_rows * 100.0) if n_rows else 0.0
        empty_pct = (empty_count / n_rows * 100.0) if n_rows else 0.0
        print(
            f"  {name:20s} {str(dtype):15s} "
            f"nulls={null_count:5d} ({null_pct:5.1f}%)  "
            f"empty={empty_count:5d} ({empty_pct:5.1f}%)"
        )
        col_stats.append(
            {
                "column": name,
                "dtype": str(dtype),
                "nulls": null_count,
                "null_pct": null_pct,
                "empty": empty_count,
                "empty_pct": empty_pct,
            }
        )
    return {"n_rows": n_rows, "n_cols": df.width, "columns": col_stats}
