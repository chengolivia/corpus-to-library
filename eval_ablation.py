"""Standalone Pass-1 candidate-generation ablation across 6 blocking/similarity arms."""

from __future__ import annotations

import argparse
import time
import tracemalloc
from pathlib import Path
from typing import Any

import polars as pl

from corpus_to_library.dedupe.candidates import (
    CandidateResult,
    exact_title_blocking,
    generate_minhash_candidates,
    generate_tfidf_candidates,
)
from corpus_to_library.dedupe.classifier import (
    CHAPTER_GROUP,
    DIFF_EDITION,
    NON_MATCH,
    TRUE_DUP,
    classify_candidate_pairs,
)
from corpus_to_library.dedupe.clustering import (
    connected_components,
    select_representatives,
)
from corpus_to_library.dedupe.evaluation import (
    evaluate_candidate_set_pr,
    evaluate_clustering,
    load_ground_truth,
    plot_ablation_comparison,
    plot_descartes_hub_schematic,
    print_ground_truth_summary,
)
from corpus_to_library.dedupe.preprocessing import (
    build_metadata_frame,
    print_corpus_summary,
)

DEFAULT_PARQUET = Path("data/metadata_20261110-223144.parquet")
DEFAULT_GROUND_TRUTH = Path("dedupe.csv")
DEFAULT_RESULTS_DIR = Path("results")


def _run_exact_blocking_only(df: pl.DataFrame, max_bucket_size: int = 200) -> CandidateResult:
    """Generate Pass-1 candidates using exact normalized title blocking alone."""
    tracemalloc.start()
    t0 = time.perf_counter()

    blocking_pairs = exact_title_blocking(df, max_bucket_size=max_bucket_size)
    pairs_df = (
        blocking_pairs.with_columns(
            pl.lit(1.0, dtype=pl.Float64).alias("similarity"),
            pl.lit(True, dtype=pl.Boolean).alias("from_blocking"),
            pl.lit(False, dtype=pl.Boolean).alias("from_method"),
        )
        .select("src", "dst", "similarity", "from_blocking", "from_method")
        .sort(["src", "dst"])
    )

    runtime_sec = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return CandidateResult(
        method="Exact Blocking",
        config_name="Exact_Blocking_Only",
        params={"max_bucket_size": max_bucket_size},
        pairs_df=pairs_df,
        runtime_sec=runtime_sec,
        peak_memory_mb=peak_bytes / (1024 * 1024),
        n_blocking_pairs=pairs_df.height,
        n_method_pairs=0,
        n_total_pairs=pairs_df.height,
        extra_stats={},
    )


def _run_all_three_union(df: pl.DataFrame, max_bucket_size: int = 200) -> CandidateResult:
    """Generate Pass-1 candidates from Exact Blocking ∪ MinHash(k=4, 32x4) ∪ TF-IDF(char 3-5, tau=0.6)."""
    tracemalloc.start()
    t0 = time.perf_counter()

    blocking_pairs = exact_title_blocking(df, max_bucket_size=max_bucket_size)
    mh_res = generate_minhash_candidates(
        df,
        k=4,
        num_hashes=128,
        num_bands=32,
        band_size=4,
        max_bucket_size=max_bucket_size,
        include_blocking=False,
    )
    tf_res = generate_tfidf_candidates(
        df,
        tau=0.6,
        ngram_mode="char_3_5",
        max_bucket_size=max_bucket_size,
        include_blocking=False,
    )

    blk_keys = blocking_pairs.select("src", "dst").with_columns(
        pl.lit(True).alias("from_blocking")
    )
    mh_keys = mh_res.pairs_df.select(
        "src", "dst", pl.col("similarity").alias("mh_sim")
    ).with_columns(pl.lit(True).alias("from_mh"))
    tf_keys = tf_res.pairs_df.select(
        "src", "dst", pl.col("similarity").alias("tf_sim")
    ).with_columns(pl.lit(True).alias("from_tf"))

    merged = (
        blk_keys.join(mh_keys, on=["src", "dst"], how="full", coalesce=True)
        .join(tf_keys, on=["src", "dst"], how="full", coalesce=True)
        .with_columns(
            pl.col("from_blocking").fill_null(False),
            pl.col("from_mh").fill_null(False),
            pl.col("from_tf").fill_null(False),
            pl.coalesce(
                [pl.col("tf_sim"), pl.col("mh_sim"), pl.lit(1.0, dtype=pl.Float64)]
            ).alias("similarity"),
            (pl.col("from_mh").fill_null(False) | pl.col("from_tf").fill_null(False)).alias(
                "from_method"
            ),
        )
        .select("src", "dst", "similarity", "from_blocking", "from_method")
        .sort(["src", "dst"])
    )

    runtime_sec = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return CandidateResult(
        method="Exact + MinHash + TF-IDF",
        config_name="All_Three_Union",
        params={"k": 4, "num_bands": 32, "band_size": 4, "tau": 0.6, "ngram_mode": "char_3_5"},
        pairs_df=merged,
        runtime_sec=runtime_sec,
        peak_memory_mb=peak_bytes / (1024 * 1024),
        n_blocking_pairs=blocking_pairs.height,
        n_method_pairs=merged.filter(pl.col("from_method")).height,
        n_total_pairs=merged.height,
        extra_stats={
            "n_minhash_pairs": mh_res.n_total_pairs,
            "n_tfidf_pairs": tf_res.n_total_pairs,
        },
    )


def _format_ablation_markdown(ablation_df: pl.DataFrame, corpus_rows: int) -> str:
    lines = [
        "# Pass-1 Candidate-Generation Ablation",
        "",
        f"- **Corpus Size:** {corpus_rows:,} documents",
        "- **MinHash/LSH Arm:** `k=4, 128 hashes, 32×4 bands`",
        "- **TF-IDF Arm:** `char_wb (3, 5), tau=0.6`",
        "",
        "| Arm | Total Candidates | Runtime (s) | Peak Mem (MB) | "
        "Pass-1 Cand P/R | Dup PW P/R | Dup B3 P/R | Chap PW P/R | Chap B3 P/R | "
        "FMR Diff Ed | FMR Unrel | TRUE_DUP Clusters | DUP+CHAP Clusters |",
        "| --- | ---: | ---: | ---: | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for r in ablation_df.iter_rows(named=True):
        lines.append(
            f"| `{r['arm']}` | {r['n_total_pairs']:,} | "
            f"{r['runtime_sec']:.2f} | {r['peak_memory_mb']:.1f} | "
            f"{r['pass1_cand_prec']:.3f}/{r['pass1_cand_rec']:.3f} | "
            f"{r['dup_pw_p']:.3f}/{r['dup_pw_r']:.3f} | "
            f"{r['dup_b3_p']:.3f}/{r['dup_b3_r']:.3f} | "
            f"{r['chap_pw_p']:.3f}/{r['chap_pw_r']:.3f} | "
            f"{r['chap_b3_p']:.3f}/{r['chap_b3_r']:.3f} | "
            f"{r['fmr_diff_editions']:.3f} ({r['fmr_diff_editions_cnt']}) | "
            f"{r['fmr_unrelated']:.3f} ({r['fmr_unrelated_cnt']}) | "
            f"{r['n_true_dup_clusters']:,} | {r['n_dup_chap_clusters']:,} |"
        )
    return "\n".join(lines) + "\n"


def run_ablation(
    parquet_path: Path = DEFAULT_PARQUET,
    ground_truth_path: Path = DEFAULT_GROUND_TRUTH,
    results_dir: Path = DEFAULT_RESULTS_DIR,
) -> pl.DataFrame:
    """Run all 6 candidate-generation ablation arms through Pass 2 & Pass 3."""
    results_dir.mkdir(parents=True, exist_ok=True)

    raw_df = pl.read_parquet(parquet_path)
    print_corpus_summary(raw_df)
    print()

    gt = load_ground_truth(ground_truth_path)
    print_ground_truth_summary(gt)
    print()

    df = build_metadata_frame(raw_df)
    all_doc_ids = df["document_id"].to_list()

    arms: list[tuple[str, CandidateResult]] = [
        ("Exact_Blocking_Only", _run_exact_blocking_only(df)),
        (
            "MinHash_Only",
            generate_minhash_candidates(
                df, k=4, num_hashes=128, num_bands=32, band_size=4, include_blocking=False
            ),
        ),
        (
            "TFIDF_Only",
            generate_tfidf_candidates(
                df, tau=0.6, ngram_mode="char_3_5", include_blocking=False
            ),
        ),
        (
            "Exact + MinHash",
            generate_minhash_candidates(
                df, k=4, num_hashes=128, num_bands=32, band_size=4, include_blocking=True
            ),
        ),
        (
            "Exact + TFIDF",
            generate_tfidf_candidates(
                df, tau=0.6, ngram_mode="char_3_5", include_blocking=True
            ),
        ),
        ("All_Three_Union", _run_all_three_union(df)),
    ]

    rows: list[dict[str, Any]] = []
    print("=== Running 6-Arm Candidate-Generation Ablation ===")
    for arm_name, cand_res in arms:
        classified = classify_candidate_pairs(df, cand_res.pairs_df)
        comp_dup, upd_dup = connected_components(classified, all_doc_ids, {TRUE_DUP})
        comp_chap, upd_chap = connected_components(
            classified, all_doc_ids, {TRUE_DUP, CHAPTER_GROUP}
        )
        reps = select_representatives(df, comp_dup)

        pass1_pr = evaluate_candidate_set_pr(gt, cand_res.pairs_df)
        metrics = evaluate_clustering(gt, comp_dup, comp_chap)

        label_counts = {
            r["edge_label"]: int(r["len"])
            for r in classified.group_by("edge_label").len().iter_rows(named=True)
        }

        row = {
            "arm": arm_name,
            "n_blocking_pairs": cand_res.n_blocking_pairs,
            "n_method_pairs": cand_res.n_method_pairs,
            "n_total_pairs": cand_res.n_total_pairs,
            "runtime_sec": round(cand_res.runtime_sec, 4),
            "peak_memory_mb": round(cand_res.peak_memory_mb, 2),
            "n_edges_true_dup": label_counts.get(TRUE_DUP, 0),
            "n_edges_chapter": label_counts.get(CHAPTER_GROUP, 0),
            "n_edges_diff_edition": label_counts.get(DIFF_EDITION, 0),
            "n_edges_non_match": label_counts.get(NON_MATCH, 0),
            "n_true_dup_clusters": comp_dup["component"].n_unique(),
            "n_dup_chap_clusters": comp_chap["component"].n_unique(),
            "n_retained_representatives": reps.height,
            "conv_updates_dup": upd_dup,
            "conv_updates_chap": upd_chap,
            **pass1_pr,
            **metrics,
        }
        rows.append(row)

    ablation_df = pl.DataFrame(rows)
    ablation_df.write_csv(results_dir / "ablation_table.csv")

    md_text = _format_ablation_markdown(ablation_df, df.height)
    (results_dir / "ablation_summary.md").write_text(md_text, encoding="utf-8")
    plot_ablation_comparison(ablation_df, results_dir)
    plot_descartes_hub_schematic(results_dir)
    print()
    print(md_text)
    print(f"Saved ablation outputs to {results_dir.resolve()}")
    return ablation_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run 6-arm Pass-1 candidate-generation ablation."
    )
    parser.add_argument("--parquet", type=Path, default=DEFAULT_PARQUET)
    parser.add_argument("--ground-truth", type=Path, default=DEFAULT_GROUND_TRUTH)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = parser.parse_args()
    run_ablation(
        parquet_path=args.parquet,
        ground_truth_path=args.ground_truth,
        results_dir=args.results_dir,
    )


if __name__ == "__main__":
    main()
