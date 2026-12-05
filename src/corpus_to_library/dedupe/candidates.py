"""Pass 1: Candidate generation via MinHash/LSH (HW4 patterns) and TF-IDF cosine similarity."""

from __future__ import annotations

import hashlib
import time
import tracemalloc
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import normalize as l2_normalize

MAX_HASH = 2**31 - 1
DEFAULT_SEED = 137


@dataclass
class CandidateResult:
    """Output of Pass 1 candidate generation with runtime and memory telemetry."""

    method: str
    config_name: str
    params: dict[str, Any]
    pairs_df: pl.DataFrame  # columns: src, dst, similarity, from_blocking, from_method
    runtime_sec: float
    peak_memory_mb: float
    n_blocking_pairs: int
    n_method_pairs: int
    n_total_pairs: int
    extra_stats: dict[str, Any]


def shingle(text: str, k: int = 3) -> set[str]:
    """Return distinct overlapping k-character substrings of ``text`` (adapted from HW4)."""
    if not text or k <= 0 or k > len(text):
        return set()
    return {text[i : i + k] for i in range(len(text) - k + 1)}


def fast_minhash_signature(
    shingles: set[str], num_hashes: int = 128, seed: int = DEFAULT_SEED
) -> np.ndarray:
    """Compute a vectorized MinHash signature over a shingle set (adapted from HW4)."""
    if num_hashes <= 0:
        raise ValueError("num_hashes must be positive")
    if not shingles:
        return np.full(num_hashes, MAX_HASH, dtype=np.int32)

    block_size = 2_048
    keys = (
        np.random.RandomState(seed)
        .randint(1, MAX_HASH, size=num_hashes)
        .astype(np.uint32)
    )
    signature = np.full(num_hashes, MAX_HASH, dtype=np.uint32)
    hashes = np.fromiter(
        (
            int(hashlib.md5(str(item).encode("utf-8")).hexdigest(), 16) % MAX_HASH
            for item in shingles
        ),
        dtype=np.uint32,
        count=len(shingles),
    )
    for start in range(0, len(hashes), block_size):
        values = keys[:, None] ^ hashes[None, start : start + block_size]
        values[values == MAX_HASH] = 0
        signature = np.minimum(signature, values.min(axis=1))
    return signature.astype(np.int32)


def build_signatures(
    documents: pl.LazyFrame,
    k: int = 3,
    num_hashes: int = 128,
    seed: int = DEFAULT_SEED,
) -> pl.LazyFrame:
    """Build a lazy ``(id, signature)`` table from ``(id, text)`` (adapted from HW4)."""

    def hash_text_batch(texts: pl.Series) -> pl.Series:
        batch_sig = [
            fast_minhash_signature(shingle(t or "", k=k), num_hashes, seed).tolist()
            for t in texts
        ]
        return pl.Series(batch_sig, dtype=pl.List(pl.Int32))

    return (
        documents.filter(
            pl.col("text").is_not_null() & (pl.col("text").str.len_chars() >= k)
        )
        .with_columns(
            pl.col("text")
            .map_batches(
                hash_text_batch, is_elementwise=True, return_dtype=pl.List(pl.Int32)
            )
            .alias("signature")
        )
        .select("id", "signature")
    )


def create_lsh_buckets(
    signatures: pl.LazyFrame,
    num_bands: int = 32,
    num_hashes: int = 128,
) -> pl.LazyFrame:
    """Group documents sharing an entire signature band (adapted from HW4)."""
    if num_bands <= 0 or num_hashes <= 0 or num_hashes % num_bands != 0:
        raise ValueError(
            f"num_hashes ({num_hashes}) must be a positive multiple of num_bands ({num_bands})"
        )
    band_width = num_hashes // num_bands
    slices = [
        pl.col("signature")
        .list.slice(i * band_width, band_width)
        .alias(f"band_{i}")
        for i in range(num_bands)
    ]
    bands = signatures.with_columns(slices)
    return (
        bands.unpivot(
            index="id",
            on=[f"band_{i}" for i in range(num_bands)],
            variable_name="band",
            value_name="key",
        )
        .group_by(["band", "key"])
        .agg(pl.col("id").sort().alias("ids"))
        .filter(pl.col("ids").list.len() > 1)
    )


def expand_bucket_pairs(
    buckets: pl.LazyFrame, max_bucket_size: int = 200
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Expand LSH buckets into unique unordered pairs ``(src, dst)`` with ``src < dst``.

    Caps any pathological mega-bucket exceeding ``max_bucket_size`` before
    quadratic expansion and reports bucket-size diagnostics.
    """
    collected = buckets.with_columns(
        pl.col("ids").list.len().alias("bucket_size")
    ).collect()

    if collected.height == 0:
        empty = pl.DataFrame(
            schema={"src": pl.String, "dst": pl.String}
        )
        return empty, {
            "n_buckets": 0,
            "max_bucket_size_seen": 0,
            "n_capped_buckets": 0,
        }

    max_seen = int(collected["bucket_size"].max())
    n_capped = int(collected.filter(pl.col("bucket_size") > max_bucket_size).height)

    capped = collected.with_columns(
        pl.when(pl.col("bucket_size") > max_bucket_size)
        .then(pl.col("ids").list.slice(0, max_bucket_size))
        .otherwise(pl.col("ids"))
        .alias("ids")
    ).with_row_index("bucket_idx")

    exploded = capped.select("bucket_idx", "ids").explode("ids")
    pairs = (
        exploded.join(exploded, on="bucket_idx", how="inner")
        .filter(pl.col("ids") < pl.col("ids_right"))
        .select(pl.col("ids").alias("src"), pl.col("ids_right").alias("dst"))
        .unique()
    )
    return pairs, {
        "n_buckets": collected.height,
        "max_bucket_size_seen": max_seen,
        "n_capped_buckets": n_capped,
    }


def exact_title_blocking(
    df: pl.DataFrame, max_bucket_size: int = 200
) -> pl.DataFrame:
    """Generate unordered pairs ``(src, dst)`` sharing a non-empty ``norm_title``."""
    valid = (
        df.filter(pl.col("norm_title").is_not_null() & (pl.col("norm_title") != ""))
        .select("document_id", "norm_title")
    )
    groups = (
        valid.group_by("norm_title")
        .agg(pl.col("document_id").sort().alias("ids"))
        .filter(pl.col("ids").list.len() > 1)
    )
    if groups.height == 0:
        return pl.DataFrame(schema={"src": pl.String, "dst": pl.String})

    groups = groups.with_columns(
        pl.col("ids").list.slice(0, max_bucket_size).alias("ids")
    ).with_row_index("block_idx")
    exploded = groups.select("block_idx", "ids").explode("ids")
    return (
        exploded.join(exploded, on="block_idx", how="inner")
        .filter(pl.col("ids") < pl.col("ids_right"))
        .select(pl.col("ids").alias("src"), pl.col("ids_right").alias("dst"))
        .unique()
    )


def _merge_blocking_and_method_pairs(
    blocking_pairs: pl.DataFrame,
    method_pairs: pl.DataFrame,  # columns: src, dst, similarity
) -> pl.DataFrame:
    """Union exact-title blocking pairs and method-retrieved pairs, preserving provenance."""
    blk = blocking_pairs.with_columns(pl.lit(True).alias("from_blocking"))
    mth = method_pairs.with_columns(pl.lit(True).alias("from_method"))
    merged = (
        blk.join(mth, on=["src", "dst"], how="full", coalesce=True)
        .with_columns(
            pl.col("from_blocking").fill_null(False),
            pl.col("from_method").fill_null(False),
            pl.col("similarity").fill_null(0.0).cast(pl.Float64),
        )
        .select("src", "dst", "similarity", "from_blocking", "from_method")
        .sort(["src", "dst"])
    )
    return merged


def _start_memory_trace() -> bool:
    """Start tracemalloc if not already active; return True if started here."""
    if tracemalloc.is_tracing():
        return False
    tracemalloc.start()
    return True


def _stop_memory_trace(started_here: bool) -> float:
    """Return peak memory in MB and stop tracemalloc if started by this call."""
    _, peak_bytes = tracemalloc.get_traced_memory()
    if started_here:
        tracemalloc.stop()
    return peak_bytes / (1024 * 1024)


def generate_minhash_candidates(
    df: pl.DataFrame,
    k: int = 3,
    num_hashes: int = 128,
    num_bands: int = 32,
    band_size: int | None = None,
    seed: int = DEFAULT_SEED,
    max_bucket_size: int = 200,
    include_blocking: bool = True,
) -> CandidateResult:
    """Run MinHash/LSH candidate generation (optionally unioned with exact-title blocking)."""
    if band_size is not None and band_size * num_bands != num_hashes:
        raise ValueError(
            f"num_bands * band_size ({num_bands} * {band_size}) != num_hashes ({num_hashes})"
        )
    else:
        band_size = num_hashes // num_bands

    owns_trace = _start_memory_trace()
    t0 = time.perf_counter()

    blocking_pairs = (
        exact_title_blocking(df, max_bucket_size=max_bucket_size)
        if include_blocking
        else pl.DataFrame(schema={"src": pl.String, "dst": pl.String})
    )

    # Guard against null/empty titles: norm_text is already "" when norm_title is "".
    docs_lazy = df.select(
        pl.col("document_id").alias("id"),
        pl.col("norm_text").alias("text"),
    ).lazy()

    signatures = build_signatures(docs_lazy, k=k, num_hashes=num_hashes, seed=seed)
    buckets = create_lsh_buckets(signatures, num_bands=num_bands, num_hashes=num_hashes)
    lsh_pairs, bucket_stats = expand_bucket_pairs(
        buckets, max_bucket_size=max_bucket_size
    )

    # Compute exact shingle Jaccard similarity for all unioned candidate pairs.
    text_map = dict(
        zip(df["document_id"].to_list(), df["norm_text"].to_list())
    )
    shingle_cache: dict[str, set[str]] = {}

    def get_shingles(doc_id: str) -> set[str]:
        if doc_id not in shingle_cache:
            shingle_cache[doc_id] = shingle(text_map.get(doc_id, "") or "", k=k)
        return shingle_cache[doc_id]

    union_keys = (
        pl.concat(
            [
                blocking_pairs.select("src", "dst"),
                lsh_pairs.select("src", "dst"),
            ]
        )
        .unique()
    )

    sims: list[float] = []
    for src, dst in union_keys.iter_rows():
        sa = get_shingles(src)
        sb = get_shingles(dst)
        if not sa or not sb:
            sims.append(0.0)
        else:
            sims.append(len(sa & sb) / len(sa | sb))

    scored_union = union_keys.with_columns(
        pl.Series("similarity", sims, dtype=pl.Float64)
    )
    lsh_scored = lsh_pairs.join(scored_union, on=["src", "dst"], how="left")
    merged = _merge_blocking_and_method_pairs(blocking_pairs, lsh_scored)
    # Fill similarity for blocking-only pairs from scored_union.
    merged = (
        merged.drop("similarity")
        .join(scored_union, on=["src", "dst"], how="left")
        .select("src", "dst", "similarity", "from_blocking", "from_method")
        .sort(["src", "dst"])
    )

    runtime_sec = time.perf_counter() - t0
    peak_memory_mb = _stop_memory_trace(owns_trace)

    config_name = f"MinHash_k{k}_b{num_bands}x{band_size}"
    return CandidateResult(
        method="MinHash/LSH",
        config_name=config_name,
        params={
            "k": k,
            "num_hashes": num_hashes,
            "num_bands": num_bands,
            "band_size": band_size,
            "seed": seed,
            "max_bucket_size": max_bucket_size,
            "include_blocking": include_blocking,
        },
        pairs_df=merged,
        runtime_sec=runtime_sec,
        peak_memory_mb=peak_memory_mb,
        n_blocking_pairs=blocking_pairs.height,
        n_method_pairs=lsh_pairs.height,
        n_total_pairs=merged.height,
        extra_stats=bucket_stats,
    )


def _build_tfidf_vectorizer(ngram_mode: str):
    """Create a scikit-learn TF-IDF vectorizer for ``char_3_5`` or ``word_char``."""
    if ngram_mode == "char_3_5":
        return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    if ngram_mode == "word_char":
        return FeatureUnion(
            [
                ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True)),
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
            ]
        )
    raise ValueError(f"Unsupported ngram_mode: {ngram_mode!r}")


def generate_tfidf_candidates(
    df: pl.DataFrame,
    tau: float = 0.6,
    ngram_mode: str = "char_3_5",
    max_bucket_size: int = 200,
    include_blocking: bool = True,
) -> CandidateResult:
    """Run sparse TF-IDF cosine similarity (``X @ X.T``), optionally unioned with blocking."""
    owns_trace = _start_memory_trace()
    t0 = time.perf_counter()

    blocking_pairs = (
        exact_title_blocking(df, max_bucket_size=max_bucket_size)
        if include_blocking
        else pl.DataFrame(schema={"src": pl.String, "dst": pl.String})
    )

    # Exclude empty norm_text rows so null-title documents never vectorize or collide.
    non_empty = df.filter(
        pl.col("norm_text").is_not_null() & (pl.col("norm_text") != "")
    ).select("document_id", "norm_text")
    doc_ids = non_empty["document_id"].to_list()
    texts = non_empty["norm_text"].to_list()
    id_to_idx = {doc_id: idx for idx, doc_id in enumerate(doc_ids)}

    if len(texts) >= 2:
        vectorizer = _build_tfidf_vectorizer(ngram_mode)
        X = vectorizer.fit_transform(texts)
        if ngram_mode == "word_char":
            X = l2_normalize(X, norm="l2", copy=False)
        sim_matrix = (X @ X.T).tocoo()
        upper = sp.triu(sim_matrix, k=1)
        mask = upper.data >= tau
        rows = upper.row[mask]
        cols = upper.col[mask]
        vals = upper.data[mask]

        src_list: list[str] = []
        dst_list: list[str] = []
        sim_list: list[float] = []
        for r, c, v in zip(rows.tolist(), cols.tolist(), vals.tolist()):
            id_a = doc_ids[r]
            id_b = doc_ids[c]
            if id_a < id_b:
                src_list.append(id_a)
                dst_list.append(id_b)
            else:
                src_list.append(id_b)
                dst_list.append(id_a)
            sim_list.append(float(v))

        tfidf_pairs = pl.DataFrame(
            {
                "src": pl.Series(src_list, dtype=pl.String),
                "dst": pl.Series(dst_list, dtype=pl.String),
                "similarity": pl.Series(sim_list, dtype=pl.Float64),
            }
        )
    else:
        X = None
        tfidf_pairs = pl.DataFrame(
            schema={"src": pl.String, "dst": pl.String, "similarity": pl.Float64}
        )

    merged = _merge_blocking_and_method_pairs(blocking_pairs, tfidf_pairs)

    # Populate exact TF-IDF cosine similarity for blocking-only pairs where sim < tau.
    if X is not None and merged.filter(~pl.col("from_method")).height > 0:
        sims_all: list[float] = []
        for src, dst, sim, from_method in merged.select(
            "src", "dst", "similarity", "from_method"
        ).iter_rows():
            if from_method:
                sims_all.append(float(sim))
            else:
                ia = id_to_idx.get(src)
                ib = id_to_idx.get(dst)
                if ia is None or ib is None:
                    sims_all.append(0.0)
                else:
                    sims_all.append(float((X[ia].multiply(X[ib])).sum()))
        merged = merged.with_columns(pl.Series("similarity", sims_all, dtype=pl.Float64))

    runtime_sec = time.perf_counter() - t0
    peak_memory_mb = _stop_memory_trace(owns_trace)

    config_name = f"TFIDF_{ngram_mode}_tau{tau:.1f}"
    return CandidateResult(
        method="TF-IDF",
        config_name=config_name,
        params={
            "tau": tau,
            "ngram_mode": ngram_mode,
            "max_bucket_size": max_bucket_size,
            "include_blocking": include_blocking,
        },
        pairs_df=merged,
        runtime_sec=runtime_sec,
        peak_memory_mb=peak_memory_mb,
        n_blocking_pairs=blocking_pairs.height,
        n_method_pairs=tfidf_pairs.height,
        n_total_pairs=merged.height,
        extra_stats={"vocab_size": int(X.shape[1]) if X is not None else 0},
    )
