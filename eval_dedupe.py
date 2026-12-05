"""End-to-end philosophy corpus deduplication, TF-IDF vs. MinHash/LSH sweep, and evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import polars as pl

from corpus_to_library.dedupe.candidates import (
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
    collect_error_rows,
    evaluate_clustering,
    evaluate_pass1_method_only,
    load_ground_truth,
    plot_cluster_size_distribution,
    plot_pr_comparison,
    print_ground_truth_summary,
)
from corpus_to_library.dedupe.preprocessing import (
    build_metadata_frame,
    print_corpus_summary,
)

DEFAULT_PARQUET = Path("data/metadata_20261110-223144.parquet")
DEFAULT_GROUND_TRUTH = Path("dedupe.csv")
DEFAULT_RESULTS_DIR = Path("results")


def _cluster_sizes(comp_df: pl.DataFrame) -> list[int]:
    return (
        comp_df.group_by("component")
        .agg(pl.len().alias("size"))["size"]
        .to_list()
    )


def _format_markdown_summary(
    comparison_df: pl.DataFrame,
    best_mh: dict[str, Any],
    best_tf: dict[str, Any],
    rule_counts_by_config: dict[str, list[dict[str, Any]]],
    corpus_rows: int,
    error_count_summary: dict[str, int],
) -> str:
    lines: list[str] = [
        "# Philosophy Corpus Deduplication: MinHash/LSH vs. TF-IDF Comparison",
        "",
        f"- **Corpus Size:** {corpus_rows:,} documents",
        f"- **Best MinHash/LSH Config:** `{best_mh['config_name']}` "
        f"(True Dup PW P/R = {best_mh['dup_pw_p']:.3f}/{best_mh['dup_pw_r']:.3f}, "
        f"B3 P/R = {best_mh['dup_b3_p']:.3f}/{best_mh['dup_b3_r']:.3f}; "
        f"Chapters PW P/R = {best_mh['chap_pw_p']:.3f}/{best_mh['chap_pw_r']:.3f}; "
        f"Runtime = {best_mh['runtime_sec']:.2f}s, Peak Mem = {best_mh['peak_memory_mb']:.1f} MB)",
        f"- **Best TF-IDF Config:** `{best_tf['config_name']}` "
        f"(True Dup PW P/R = {best_tf['dup_pw_p']:.3f}/{best_tf['dup_pw_r']:.3f}, "
        f"B3 P/R = {best_tf['dup_b3_p']:.3f}/{best_tf['dup_b3_r']:.3f}; "
        f"Chapters PW P/R = {best_tf['chap_pw_p']:.3f}/{best_tf['chap_pw_r']:.3f}; "
        f"Runtime = {best_tf['runtime_sec']:.2f}s, Peak Mem = {best_tf['peak_memory_mb']:.1f} MB)",
        "",
        "## Benchmark Table",
        "",
        "| Config | Method | Method Pairs | Total Pairs | Runtime (s) | Peak Mem (MB) | "
        "Pass-1 Cand P/R | Dup PW P/R | Dup B3 P/R | Chap PW P/R | Chap B3 P/R | "
        "FMR Diff Ed | FMR Unrel | TRUE_DUP Clusters |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- | --- | ---: | ---: | ---: |",
    ]

    for r in comparison_df.iter_rows(named=True):
        lines.append(
            f"| `{r['config_name']}` | {r['method']} | {r['n_method_pairs']:,} | {r['n_total_pairs']:,} | "
            f"{r['runtime_sec']:.2f} | {r['peak_memory_mb']:.1f} | "
            f"{r['pass1_method_cand_prec']:.3f}/{r['pass1_method_cand_rec']:.3f} | "
            f"{r['dup_pw_p']:.3f}/{r['dup_pw_r']:.3f} | "
            f"{r['dup_b3_p']:.3f}/{r['dup_b3_r']:.3f} | "
            f"{r['chap_pw_p']:.3f}/{r['chap_pw_r']:.3f} | "
            f"{r['chap_b3_p']:.3f}/{r['chap_b3_r']:.3f} | "
            f"{r['fmr_diff_editions']:.3f} ({r['fmr_diff_editions_cnt']}) | "
            f"{r['fmr_unrelated']:.3f} ({r['fmr_unrelated_cnt']}) | "
            f"{r['n_true_dup_clusters']:,} |"
        )

    lines.extend(["", "## Pass 2 Rule Firing Breakdown (Best Configs)", ""])
    for cfg_name in (best_mh["config_name"], best_tf["config_name"]):
        lines.append(f"### `{cfg_name}`")
        lines.append("")
        lines.append("| Edge Label | Fired Rule | Count |")
        lines.append("| --- | --- | ---: |")
        for rc in rule_counts_by_config.get(cfg_name, []):
            lines.append(f"| `{rc['edge_label']}` | `{rc['fired_rule']}` | {rc['count']:,} |")
        lines.append("")

    lines.extend(["## Error Analysis Counts (Best Configs)", ""])
    for cfg_name, cnt in error_count_summary.items():
        lines.append(f"- `{cfg_name}`: {cnt} error rows logged in `error_analysis.csv`")

    return "\n".join(lines) + "\n"


def run_pipeline(
    parquet_path: Path = DEFAULT_PARQUET,
    ground_truth_path: Path = DEFAULT_GROUND_TRUTH,
    results_dir: Path = DEFAULT_RESULTS_DIR,
) -> pl.DataFrame:
    """Inspect inputs, run Pass 1-3 sweeps, evaluate against ground truth, and save artifacts."""
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Inspect raw Parquet & ground-truth CSV first
    raw_df = pl.read_parquet(parquet_path)
    print_corpus_summary(raw_df)
    print()

    gt = load_ground_truth(ground_truth_path)
    print_ground_truth_summary(gt)
    print()

    missing_gt = set(gt.doc_ids) - set(raw_df["document_id"].to_list())
    if missing_gt:
        raise ValueError(f"Ground-truth doc_ids missing from Parquet: {sorted(missing_gt)}")

    df = build_metadata_frame(raw_df)
    all_doc_ids = df["document_id"].to_list()

    # 2. Define Pass 1 experiment grid
    minhash_configs = [
        (3, 128, 16, 8),
        (3, 128, 32, 4),
        (3, 128, 64, 2),
        (4, 128, 16, 8),
        (4, 128, 32, 4),
        (4, 128, 64, 2),
    ]
    tfidf_modes = ["char_3_5", "word_char"]
    tfidf_taus = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    comparison_rows: list[dict[str, Any]] = []
    rule_counts_by_config: dict[str, list[dict[str, Any]]] = {}
    cached_runs: dict[str, dict[str, Any]] = {}

    def process_candidate_result(cand_res, extra_cols: dict[str, Any]) -> dict[str, Any]:
        classified = classify_candidate_pairs(df, cand_res.pairs_df)

        comp_dup, upd_dup = connected_components(classified, all_doc_ids, {TRUE_DUP})
        comp_chap, upd_chap = connected_components(
            classified, all_doc_ids, {TRUE_DUP, CHAPTER_GROUP}
        )
        reps = select_representatives(df, comp_dup)

        metrics = evaluate_clustering(gt, comp_dup, comp_chap)
        pass1_metrics = evaluate_pass1_method_only(gt, classified)

        label_counts = {
            row["edge_label"]: int(row["len"])
            for row in classified.group_by("edge_label").len().iter_rows(named=True)
        }
        rule_counts = [
            {
                "edge_label": r["edge_label"],
                "fired_rule": r["fired_rule"],
                "count": int(r["len"]),
            }
            for r in classified.group_by(["edge_label", "fired_rule"])
            .len()
            .sort(["edge_label", "len"], descending=[False, True])
            .iter_rows(named=True)
        ]
        rule_counts_by_config[cand_res.config_name] = rule_counts

        row = {
            "config_name": cand_res.config_name,
            "method": cand_res.method,
            **extra_cols,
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
            **pass1_metrics,
            **metrics,
        }
        cached_runs[cand_res.config_name] = {
            "row": row,
            "classified": classified,
            "comp_dup": comp_dup,
            "comp_chap": comp_chap,
            "reps": reps,
        }
        print(
            f"[{cand_res.config_name:24s}] pairs={cand_res.n_total_pairs:6d} "
            f"time={cand_res.runtime_sec:5.2f}s mem={cand_res.peak_memory_mb:6.1f}MB | "
            f"Dup P/R={metrics['dup_pw_p']:.3f}/{metrics['dup_pw_r']:.3f} "
            f"(B3={metrics['dup_b3_p']:.3f}/{metrics['dup_b3_r']:.3f}) | "
            f"Chap P/R={metrics['chap_pw_p']:.3f}/{metrics['chap_pw_r']:.3f} | "
            f"FMR_ed={metrics['fmr_diff_editions']:.3f} FMR_unrel={metrics['fmr_unrelated']:.3f}"
        )
        return row

    print("=== Running MinHash/LSH Sweep ===")
    for k, num_hashes, num_bands, band_size in minhash_configs:
        res = generate_minhash_candidates(
            df, k=k, num_hashes=num_hashes, num_bands=num_bands, band_size=band_size
        )
        comparison_rows.append(
            process_candidate_result(
                res,
                {
                    "k": k,
                    "num_bands": num_bands,
                    "band_size": band_size,
                    "ngram_mode": None,
                    "threshold_param": band_size,
                },
            )
        )

    print("\n=== Running TF-IDF Cosine Sweep ===")
    for mode in tfidf_modes:
        for tau in tfidf_taus:
            res = generate_tfidf_candidates(df, tau=tau, ngram_mode=mode)
            comparison_rows.append(
                process_candidate_result(
                    res,
                    {
                        "k": None,
                        "num_bands": None,
                        "band_size": None,
                        "ngram_mode": mode,
                        "threshold_param": tau,
                    },
                )
            )

    comparison_df = pl.DataFrame(comparison_rows)
    comparison_df.write_csv(results_dir / "comparison_table.csv")

    # Pick best MinHash/LSH and best TF-IDF configs using Precision/Recall, FMR, and runtime/volume.
    def rank_key(r: dict[str, Any]) -> tuple[float, float, float, float, float]:
        return (
            round(r["dup_pw_p"] + r["dup_pw_r"] + r["chap_pw_p"] + r["chap_pw_r"], 6),
            -(r["fmr_diff_editions"] + r["fmr_unrelated"]),
            round(r["pass1_method_cand_prec"] + r["pass1_method_cand_rec"], 6),
            -r["runtime_sec"],
            -r["n_total_pairs"],
        )

    best_mh = max(
        [r for r in comparison_rows if r["method"] == "MinHash/LSH"], key=rank_key
    )
    best_tf = max(
        [r for r in comparison_rows if r["method"] == "TF-IDF"], key=rank_key
    )
    overall_best = max([best_mh, best_tf], key=rank_key)

    # Save error analysis for the best MinHash and best TF-IDF configs (and avoid empty file if 0 errors).
    error_rows: list[dict[str, Any]] = []
    error_count_summary: dict[str, int] = {}
    for cfg_name in dict.fromkeys([best_mh["config_name"], best_tf["config_name"]]):
        run = cached_runs[cfg_name]
        errs = collect_error_rows(
            cfg_name,
            gt,
            df,
            run["classified"],
            run["comp_dup"],
            run["comp_chap"],
        )
        error_rows.extend(errs)
        error_count_summary[cfg_name] = len(errs)

    if error_rows:
        pl.DataFrame(error_rows).write_csv(results_dir / "error_analysis.csv")
    else:
        pl.DataFrame(
            schema={
                "config_name": pl.String,
                "eval_target": pl.String,
                "error_type": pl.String,
                "ground_truth_category": pl.String,
                "group_a": pl.Int64,
                "group_b": pl.Int64,
                "doc_id_a": pl.String,
                "doc_id_b": pl.String,
                "title_a": pl.String,
                "title_b": pl.String,
                "authors_a": pl.String,
                "authors_b": pl.String,
                "publication_year_a": pl.Int64,
                "publication_year_b": pl.Int64,
                "edition_a": pl.String,
                "edition_b": pl.String,
                "pdf_name_a": pl.String,
                "pdf_name_b": pl.String,
                "in_candidates": pl.Boolean,
                "predicted_edge_label": pl.String,
                "fired_rule": pl.String,
                "similarity_score": pl.Float64,
            }
        ).write_csv(results_dir / "error_analysis.csv")

    # Save Markdown summary
    md_text = _format_markdown_summary(
        comparison_df,
        best_mh,
        best_tf,
        rule_counts_by_config,
        df.height,
        error_count_summary,
    )
    (results_dir / "comparison_summary.md").write_text(md_text, encoding="utf-8")

    # Save publication-quality plots
    plot_pr_comparison(comparison_df, results_dir)
    cluster_sizes_map = {
        f"{best_mh['config_name']} (TRUE_DUP)": _cluster_sizes(
            cached_runs[best_mh["config_name"]]["comp_dup"]
        ),
        f"{best_tf['config_name']} (TRUE_DUP)": _cluster_sizes(
            cached_runs[best_tf["config_name"]]["comp_dup"]
        ),
        f"{best_mh['config_name']} (DUP+CHAP)": _cluster_sizes(
            cached_runs[best_mh["config_name"]]["comp_chap"]
        ),
        f"{best_tf['config_name']} (DUP+CHAP)": _cluster_sizes(
            cached_runs[best_tf["config_name"]]["comp_chap"]
        ),
    }
    plot_cluster_size_distribution(cluster_sizes_map, results_dir)

    # Save best deduplicated corpus & component assignments
    best_run = cached_runs[overall_best["config_name"]]
    best_run["reps"].write_parquet(results_dir / "deduplicated_corpus.parquet")
    best_run["comp_dup"].write_parquet(results_dir / "cluster_assignments.parquet")

    print(f"\nSaved all report artifacts to {results_dir.resolve()}")
    return comparison_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run philosophy corpus deduplication comparison and evaluation."
    )
    parser.add_argument(
        "--parquet",
        type=Path,
        default=DEFAULT_PARQUET,
        help="Path to VLM-extracted metadata Parquet file.",
    )
    parser.add_argument(
        "--ground-truth",
        type=Path,
        default=DEFAULT_GROUND_TRUTH,
        help="Path to ground-truth dedupe.csv file.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Directory to write comparison tables, error analysis, and plots.",
    )
    args = parser.parse_args()
    run_pipeline(
        parquet_path=args.parquet,
        ground_truth_path=args.ground_truth,
        results_dir=args.results_dir,
    )


if __name__ == "__main__":
    main()
