"""Evaluation metrics (Pairwise P/R/F1, B-cubed P/R/F1, False-Merge Rate) and plotting."""

from __future__ import annotations

import itertools
import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl

from corpus_to_library.dedupe.classifier import CHAPTER_GROUP, TRUE_DUP

CAT_TRUE_DUP = "TRUE_DUPLICATE"
CAT_CHAPTERS = "CHAPTERS"
CAT_DIFF_EDITIONS = "DIFF_EDITIONS"
CAT_UNRELATED = "UNRELATED"


def canonicalize_category(raw_category: str) -> str:
    """Map ground-truth category labels from ``dedupe.csv`` to canonical constants."""
    c = raw_category.strip().lower()
    if c.startswith("true duplicate"):
        return CAT_TRUE_DUP
    if c.startswith("chapter"):
        return CAT_CHAPTERS
    if c.startswith("different edition"):
        return CAT_DIFF_EDITIONS
    if c.startswith("non match") or c.startswith("unrelated"):
        return CAT_UNRELATED
    raise ValueError(f"Unrecognized ground-truth category: {raw_category!r}")


@dataclass
class GroundTruthData:
    """Parsed ground-truth groups, documents, and intra-group unordered pairs."""

    raw_df: pl.DataFrame
    doc_ids: list[str]
    doc_to_group: dict[str, int]
    doc_to_category: dict[str, str]
    group_to_docs: dict[int, list[str]]
    group_to_category: dict[int, str]
    pairs_by_category: dict[str, set[tuple[str, str]]]
    pair_to_group: dict[tuple[str, str], int]
    category_doc_counts: dict[str, int]
    category_group_counts: dict[str, int]


def load_ground_truth(csv_path: str | Path) -> GroundTruthData:
    """Load ``dedupe.csv`` and expand each group into unordered intra-group pairs."""
    df = pl.read_csv(csv_path)
    group_col = "group_num" if "group_num" in df.columns else "group_id"
    required = {group_col, "category", "doc_id"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {csv_path}: {sorted(missing)}")

    doc_to_group: dict[str, int] = {}
    doc_to_category: dict[str, str] = {}
    group_to_docs: dict[int, list[str]] = defaultdict(list)
    group_to_category: dict[int, str] = {}
    cat_docs: dict[str, int] = defaultdict(int)
    cat_groups: dict[str, set[int]] = defaultdict(set)

    for row in df.iter_rows(named=True):
        gid = int(row[group_col])
        cat = canonicalize_category(str(row["category"]))
        doc_id = str(row["doc_id"]).strip()

        doc_to_group[doc_id] = gid
        doc_to_category[doc_id] = cat
        group_to_docs[gid].append(doc_id)
        group_to_category[gid] = cat
        cat_docs[cat] += 1
        cat_groups[cat].add(gid)

    pairs_by_category: dict[str, set[tuple[str, str]]] = {
        CAT_TRUE_DUP: set(),
        CAT_CHAPTERS: set(),
        CAT_DIFF_EDITIONS: set(),
        CAT_UNRELATED: set(),
    }
    pair_to_group: dict[tuple[str, str], int] = {}

    for gid, docs in group_to_docs.items():
        cat = group_to_category[gid]
        sorted_docs = sorted(set(docs))
        for u, v in itertools.combinations(sorted_docs, 2):
            pair = (u, v)
            pairs_by_category[cat].add(pair)
            pair_to_group[pair] = gid

    return GroundTruthData(
        raw_df=df,
        doc_ids=sorted(doc_to_group.keys()),
        doc_to_group=doc_to_group,
        doc_to_category=doc_to_category,
        group_to_docs=dict(group_to_docs),
        group_to_category=group_to_category,
        pairs_by_category=pairs_by_category,
        pair_to_group=pair_to_group,
        category_doc_counts=dict(cat_docs),
        category_group_counts={k: len(v) for k, v in cat_groups.items()},
    )


def print_ground_truth_summary(gt: GroundTruthData) -> None:
    """Print summary counts for ``dedupe.csv``."""
    print(
        f"=== Ground-Truth Summary (rows={gt.raw_df.height}, "
        f"unique_docs={len(gt.doc_ids)}, groups={len(gt.group_to_docs)}) ==="
    )
    for cat in (CAT_TRUE_DUP, CAT_CHAPTERS, CAT_DIFF_EDITIONS, CAT_UNRELATED):
        print(
            f"  {cat:16s}: docs={gt.category_doc_counts.get(cat, 0):2d}, "
            f"groups={gt.category_group_counts.get(cat, 0):2d}, "
            f"intra_pairs={len(gt.pairs_by_category.get(cat, set())):3d}"
        )


def compute_pairwise_prf(
    eval_doc_ids: list[str],
    pred_cluster_map: dict[str, str],
    gold_positive_pairs: set[tuple[str, str]],
    ignored_positive_pairs: set[tuple[str, str]] | None = None,
) -> dict[str, float | int]:
    """Compute Pairwise Precision and Recall over unordered pairs in ``eval_doc_ids``.

    Any pair in ``ignored_positive_pairs`` (e.g., ``True Duplicate`` pairs when
    evaluating ``Chapters`` on ``TRUE_DUP + CHAPTER_GROUP`` clusters) is excluded
    from the false-positive count.
    """
    ignored = ignored_positive_pairs or set()
    sorted_docs = sorted(eval_doc_ids)
    pred_pos: set[tuple[str, str]] = set()
    for u, v in itertools.combinations(sorted_docs, 2):
        if pred_cluster_map.get(u, u) == pred_cluster_map.get(v, v):
            pred_pos.add((u, v))

    tp = len(pred_pos & gold_positive_pairs)
    fp = len((pred_pos - gold_positive_pairs) - ignored)
    fn = len(gold_positive_pairs - pred_pos)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
    }


def compute_bcubed_prf(
    eval_doc_ids: list[str],
    pred_cluster_map: dict[str, str],
    gold_cluster_map: dict[str, str],
    all_universe_docs: list[str] | None = None,
) -> dict[str, float]:
    """Compute B-cubed Precision and Recall (Amigó et al., 2009).

    Args:
        eval_doc_ids: Documents whose per-item B-cubed scores are averaged.
        pred_cluster_map: Mapping ``doc_id -> predicted_component``.
        gold_cluster_map: Mapping ``doc_id -> gold_cluster_id``.
        all_universe_docs: Optional larger doc set used when counting predicted
            cluster membership ``C(d)`` (defaults to ``eval_doc_ids``).
    """
    if not eval_doc_ids:
        return {"precision": 0.0, "recall": 0.0}

    universe = all_universe_docs if all_universe_docs is not None else eval_doc_ids
    pred_groups: dict[str, set[str]] = defaultdict(set)
    for d in universe:
        pred_groups[pred_cluster_map.get(d, d)].add(d)

    gold_groups: dict[str, set[str]] = defaultdict(set)
    for d in universe:
        gold_groups[gold_cluster_map.get(d, d)].add(d)

    prec_sum = 0.0
    rec_sum = 0.0
    for d in eval_doc_ids:
        c_d = pred_groups[pred_cluster_map.get(d, d)]
        g_d = gold_groups[gold_cluster_map.get(d, d)]
        overlap = len(c_d & g_d)
        prec_sum += overlap / len(c_d)
        rec_sum += overlap / len(g_d)

    precision = prec_sum / len(eval_doc_ids)
    recall = rec_sum / len(eval_doc_ids)
    return {"precision": precision, "recall": recall}


def compute_false_merge_rate(
    negative_pairs: set[tuple[str, str]],
    pred_cluster_map: dict[str, str],
) -> tuple[float, int, int]:
    """Return ``(rate, n_falsely_merged, n_total)`` for a negative ground-truth category."""
    n_total = len(negative_pairs)
    if n_total == 0:
        return 0.0, 0, 0
    n_merged = sum(
        1 for u, v in negative_pairs if pred_cluster_map.get(u, u) == pred_cluster_map.get(v, v)
    )
    return n_merged / n_total, n_merged, n_total


def evaluate_clustering(
    gt: GroundTruthData,
    dup_components_df: pl.DataFrame,
    dup_chap_components_df: pl.DataFrame,
) -> dict[str, Any]:
    """Score ``TRUE_DUP`` and ``TRUE_DUP + CHAPTER_GROUP`` clusters against ``dedupe.csv``."""
    dup_map = dict(
        zip(
            dup_components_df["document_id"].to_list(),
            dup_components_df["component"].to_list(),
        )
    )
    chap_map = dict(
        zip(
            dup_chap_components_df["document_id"].to_list(),
            dup_chap_components_df["component"].to_list(),
        )
    )

    # 1. True Duplicate evaluation on TRUE_DUP clusters over all 90 labeled docs.
    gold_dup_clusters: dict[str, str] = {}
    for d in gt.doc_ids:
        if gt.doc_to_category[d] == CAT_TRUE_DUP:
            gold_dup_clusters[d] = f"gt_{gt.doc_to_group[d]}"
        else:
            gold_dup_clusters[d] = f"singleton_{d}"

    dup_pw = compute_pairwise_prf(
        gt.doc_ids, dup_map, gt.pairs_by_category[CAT_TRUE_DUP]
    )
    dup_b3 = compute_bcubed_prf(
        gt.doc_ids, dup_map, gold_dup_clusters, all_universe_docs=gt.doc_ids
    )

    # 2. Chapters evaluation on TRUE_DUP + CHAPTER_GROUP clusters.
    # True Duplicate pairs are excluded from FP and retain their gold groups in B-cubed.
    gold_chap_clusters: dict[str, str] = {}
    for d in gt.doc_ids:
        cat = gt.doc_to_category[d]
        if cat in (CAT_CHAPTERS, CAT_TRUE_DUP):
            gold_chap_clusters[d] = f"gt_{gt.doc_to_group[d]}"
        else:
            gold_chap_clusters[d] = f"singleton_{d}"

    non_dup_docs = [d for d in gt.doc_ids if gt.doc_to_category[d] != CAT_TRUE_DUP]
    chap_pw = compute_pairwise_prf(
        gt.doc_ids,
        chap_map,
        gt.pairs_by_category[CAT_CHAPTERS],
        ignored_positive_pairs=gt.pairs_by_category[CAT_TRUE_DUP],
    )
    chap_b3 = compute_bcubed_prf(
        non_dup_docs, chap_map, gold_chap_clusters, all_universe_docs=gt.doc_ids
    )

    # 3. False-Merge Rates on TRUE_DUP clusters.
    fmr_diff_ed, fm_diff_n, fm_diff_tot = compute_false_merge_rate(
        gt.pairs_by_category[CAT_DIFF_EDITIONS], dup_map
    )
    fmr_unrel, fm_unrel_n, fm_unrel_tot = compute_false_merge_rate(
        gt.pairs_by_category[CAT_UNRELATED], dup_map
    )

    return {
        "dup_pw_p": dup_pw["precision"],
        "dup_pw_r": dup_pw["recall"],
        "dup_tp": dup_pw["tp"],
        "dup_fp": dup_pw["fp"],
        "dup_fn": dup_pw["fn"],
        "dup_b3_p": dup_b3["precision"],
        "dup_b3_r": dup_b3["recall"],
        "chap_pw_p": chap_pw["precision"],
        "chap_pw_r": chap_pw["recall"],
        "chap_tp": chap_pw["tp"],
        "chap_fp": chap_pw["fp"],
        "chap_fn": chap_pw["fn"],
        "chap_b3_p": chap_b3["precision"],
        "chap_b3_r": chap_b3["recall"],
        "fmr_diff_editions": fmr_diff_ed,
        "fmr_diff_editions_cnt": f"{fm_diff_n}/{fm_diff_tot}",
        "fmr_unrelated": fmr_unrel,
        "fmr_unrelated_cnt": f"{fm_unrel_n}/{fm_unrel_tot}",
    }


def evaluate_candidate_set_pr(
    gt: GroundTruthData,
    pairs_df: pl.DataFrame,
) -> dict[str, float]:
    """Measure Pass-1 candidate Precision and Recall for a full candidate pair set."""
    gt_set = set(gt.doc_ids)
    retrieved_gt: set[tuple[str, str]] = set()
    for src, dst in pairs_df.filter(
        pl.col("src").is_in(list(gt_set)) & pl.col("dst").is_in(list(gt_set))
    ).select("src", "dst").iter_rows():
        retrieved_gt.add((src, dst))

    gold_dup = gt.pairs_by_category[CAT_TRUE_DUP]
    gold_chap = gt.pairs_by_category[CAT_CHAPTERS]
    gold_pos_all = gold_dup | gold_chap

    tp_dup = len(retrieved_gt & gold_dup)
    tp_chap = len(retrieved_gt & gold_chap)
    tp_all = len(retrieved_gt & gold_pos_all)
    fp_all = len(retrieved_gt - gold_pos_all)

    dup_rec = tp_dup / len(gold_dup) if gold_dup else 0.0
    chap_rec = tp_chap / len(gold_chap) if gold_chap else 0.0
    cand_prec = tp_all / (tp_all + fp_all) if (tp_all + fp_all) > 0 else 0.0
    cand_rec = tp_all / len(gold_pos_all) if gold_pos_all else 0.0
    return {
        "pass1_cand_dup_recall": dup_rec,
        "pass1_cand_chap_recall": chap_rec,
        "pass1_cand_prec": cand_prec,
        "pass1_cand_rec": cand_rec,
    }


def evaluate_pass1_method_only(
    gt: GroundTruthData,
    classified_pairs: pl.DataFrame,
) -> dict[str, float]:
    """Measure pure Pass-1 method recall/precision (before exact-title blocking union).

    Evaluates pairs retrieved directly by MinHash/LSH or TF-IDF (``from_method == True``)
    against ``True Duplicate`` and ``Chapters`` ground-truth pairs.
    """
    method_df = classified_pairs.filter(pl.col("from_method"))
    gt_set = set(gt.doc_ids)
    retrieved_gt: set[tuple[str, str]] = set()
    for src, dst in method_df.filter(
        pl.col("src").is_in(list(gt_set)) & pl.col("dst").is_in(list(gt_set))
    ).select("src", "dst").iter_rows():
        retrieved_gt.add((src, dst))

    gold_dup = gt.pairs_by_category[CAT_TRUE_DUP]
    gold_chap = gt.pairs_by_category[CAT_CHAPTERS]
    gold_pos_all = gold_dup | gold_chap

    tp_dup = len(retrieved_gt & gold_dup)
    tp_chap = len(retrieved_gt & gold_chap)
    tp_all = len(retrieved_gt & gold_pos_all)
    fp_all = len(retrieved_gt - gold_pos_all)

    dup_rec = tp_dup / len(gold_dup) if gold_dup else 0.0
    chap_rec = tp_chap / len(gold_chap) if gold_chap else 0.0
    cand_prec = tp_all / (tp_all + fp_all) if (tp_all + fp_all) > 0 else 0.0
    cand_rec = tp_all / len(gold_pos_all) if gold_pos_all else 0.0
    return {
        "pass1_method_dup_recall": dup_rec,
        "pass1_method_chap_recall": chap_rec,
        "pass1_method_cand_prec": cand_prec,
        "pass1_method_cand_rec": cand_rec,
    }


def collect_error_rows(
    config_name: str,
    gt: GroundTruthData,
    df: pl.DataFrame,
    classified_pairs: pl.DataFrame,
    dup_components_df: pl.DataFrame,
    dup_chap_components_df: pl.DataFrame,
) -> list[dict[str, Any]]:
    """Extract all FP and FN pairs on ``dedupe.csv`` with full metadata for error analysis."""
    doc_lookup = {row["document_id"]: row for row in df.to_dicts()}
    dup_map = dict(
        zip(
            dup_components_df["document_id"].to_list(),
            dup_components_df["component"].to_list(),
        )
    )
    chap_map = dict(
        zip(
            dup_chap_components_df["document_id"].to_list(),
            dup_chap_components_df["component"].to_list(),
        )
    )

    pair_info: dict[tuple[str, str], dict[str, Any]] = {}
    gt_set = set(gt.doc_ids)
    for row in classified_pairs.filter(
        pl.col("src").is_in(list(gt_set)) & pl.col("dst").is_in(list(gt_set))
    ).iter_rows(named=True):
        pair_info[(row["src"], row["dst"])] = row

    def make_row(
        eval_target: str,
        error_type: str,
        gt_cat: str,
        u: str,
        v: str,
    ) -> dict[str, Any]:
        da = doc_lookup.get(u, {})
        db = doc_lookup.get(v, {})
        info = pair_info.get((u, v))
        return {
            "config_name": config_name,
            "eval_target": eval_target,
            "error_type": error_type,
            "ground_truth_category": gt_cat,
            "group_a": gt.doc_to_group.get(u),
            "group_b": gt.doc_to_group.get(v),
            "doc_id_a": u,
            "doc_id_b": v,
            "title_a": da.get("title"),
            "title_b": db.get("title"),
            "authors_a": "; ".join(da.get("authors") or []),
            "authors_b": "; ".join(db.get("authors") or []),
            "publication_year_a": da.get("publication_year"),
            "publication_year_b": db.get("publication_year"),
            "edition_a": da.get("edition"),
            "edition_b": db.get("edition"),
            "pdf_name_a": da.get("pdf_name"),
            "pdf_name_b": db.get("pdf_name"),
            "in_candidates": info is not None,
            "predicted_edge_label": info["edge_label"] if info else "NOT_CANDIDATE",
            "fired_rule": info["fired_rule"] if info else "not_retrieved",
            "similarity_score": round(float(info["similarity"]), 4) if info else 0.0,
        }

    errors: list[dict[str, Any]] = []
    gold_dup = gt.pairs_by_category[CAT_TRUE_DUP]
    gold_chap = gt.pairs_by_category[CAT_CHAPTERS]
    sorted_docs = sorted(gt.doc_ids)

    for u, v in itertools.combinations(sorted_docs, 2):
        pair = (u, v)
        same_dup = dup_map.get(u, u) == dup_map.get(v, v)
        same_chap = chap_map.get(u, u) == chap_map.get(v, v)
        gt_cat_u = gt.doc_to_category[u]
        gt_cat_v = gt.doc_to_category[v]
        pair_cat = gt_cat_u if gt.doc_to_group[u] == gt.doc_to_group[v] else "CROSS_GROUP"

        if pair in gold_dup and not same_dup:
            errors.append(make_row("True Duplicate", "FN", pair_cat, u, v))
        elif pair not in gold_dup and same_dup:
            errors.append(make_row("True Duplicate", "FP", pair_cat, u, v))

        if pair in gold_chap and not same_chap:
            errors.append(make_row("Chapters", "FN", pair_cat, u, v))
        elif pair not in gold_chap and pair not in gold_dup and same_chap:
            errors.append(make_row("Chapters", "FP", pair_cat, u, v))

    return errors


def _setup_matplotlib():
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "figure.dpi": 150,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    return plt


def plot_pr_comparison(
    comparison_df: pl.DataFrame,
    out_dir: Path,
) -> tuple[Path, Path]:
    """Generate publication-quality Precision/Recall & Runtime comparison figures."""
    plt = _setup_matplotlib()
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = comparison_df.to_dicts()
    mh_rows = [r for r in rows if r["method"] == "MinHash/LSH"]
    tf_char = [r for r in rows if r["method"] == "TF-IDF" and r.get("ngram_mode") == "char_3_5"]
    tf_wc = [r for r in rows if r["method"] == "TF-IDF" and r.get("ngram_mode") == "word_char"]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))

    # Panel 1: TF-IDF Sweep vs tau (Pass-1 Candidate Recall/Precision & End-to-End Dup PW Prec)
    ax = axes[0]
    if tf_char:
        taus = [r["threshold_param"] for r in tf_char]
        ax.plot(taus, [r["pass1_method_cand_rec"] for r in tf_char], "o-", lw=2, color="#2b5c8f", label="Char (3–5) Pass-1 Rec")
        ax.plot(taus, [r["pass1_method_cand_prec"] for r in tf_char], "s--", lw=1.8, color="#d1495b", label="Char (3–5) Pass-1 Prec")
        ax.plot(taus, [r["dup_pw_p"] for r in tf_char], "^-", lw=1.8, color="#2a9d8f", label="End-to-End Dup PW Prec")
    if tf_wc:
        taus_wc = [r["threshold_param"] for r in tf_wc]
        ax.plot(taus_wc, [r["pass1_method_cand_rec"] for r in tf_wc], "d:", lw=1.6, color="#e9c46a", label="Word+Char Pass-1 Rec")
    ax.set_title("TF-IDF Cosine Precision/Recall Sweep")
    ax.set_xlabel(r"Cosine Similarity Threshold ($\tau$)")
    ax.set_ylabel("Precision / Recall")
    ax.set_ylim(-0.02, 1.05)
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(loc="lower left", frameon=True)

    # Panel 2: MinHash/LSH Configurations (Pass-1 Candidate Recall/Prec vs End-to-End Dup PW Prec)
    ax = axes[1]
    if mh_rows:
        labels = [
            f"k={r['k']}\n{r['num_bands']}×{r['band_size']}"
            for r in mh_rows
        ]
        x = list(range(len(mh_rows)))
        w = 0.26
        ax.bar([i - w for i in x], [r["pass1_method_cand_rec"] for r in mh_rows], width=w, label="Pass-1 Cand Rec", color="#2b5c8f")
        ax.bar(x, [r["pass1_method_cand_prec"] for r in mh_rows], width=w, label="Pass-1 Cand Prec", color="#d1495b")
        ax.bar([i + w for i in x], [r["dup_pw_p"] for r in mh_rows], width=w, label="End-to-End Dup PW Prec", color="#2a9d8f")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
    ax.set_title("MinHash/LSH Precision/Recall (128 hashes)")
    ax.set_xlabel("Shingle Size & Band Config")
    ax.set_ylabel("Precision / Recall")
    ax.set_ylim(0.0, 1.08)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(loc="lower right", frameon=True)

    # Panel 3: Candidate Pairs vs Runtime trade-off
    ax = axes[2]
    if mh_rows:
        ax.scatter(
            [r["n_total_pairs"] for r in mh_rows],
            [r["runtime_sec"] for r in mh_rows],
            s=70,
            marker="o",
            color="#2b5c8f",
            label="MinHash/LSH",
            zorder=3,
        )
        for r in mh_rows:
            dy = -10 if r["k"] == 3 else 5
            ax.annotate(
                f"k{r['k']}:{r['num_bands']}×{r['band_size']}",
                (r["n_total_pairs"], r["runtime_sec"]),
                textcoords="offset points",
                xytext=(5, dy),
                fontsize=7.5,
            )
    if tf_char:
        ax.scatter(
            [r["n_total_pairs"] for r in tf_char],
            [r["runtime_sec"] for r in tf_char],
            s=65,
            marker="s",
            color="#d1495b",
            label="TF-IDF (char 3–5)",
            zorder=3,
        )
    if tf_wc:
        ax.scatter(
            [r["n_total_pairs"] for r in tf_wc],
            [r["runtime_sec"] for r in tf_wc],
            s=65,
            marker="^",
            color="#2a9d8f",
            label="TF-IDF (word+char)",
            zorder=3,
        )
    ax.set_xscale("log")
    ax.set_title("Candidate Volume vs. Runtime")
    ax.set_xlabel("Candidate Pairs (log scale)")
    ax.set_ylabel("Wall-Clock Runtime (s)")
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(loc="upper left", frameon=True)

    fig.tight_layout()
    pdf_path = out_dir / "pr_comparison.pdf"
    png_path = out_dir / "pr_comparison.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return pdf_path, png_path


def plot_cluster_size_distribution(
    cluster_sizes_map: dict[str, list[int]],
    out_dir: Path,
) -> tuple[Path, Path]:
    """Generate log-scale cluster size distribution plot across methods."""
    plt = _setup_matplotlib()
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    markers = ["o-", "s--", "^-.", "d:"]
    colors = ["#2b5c8f", "#d1495b", "#2a9d8f", "#e9c46a"]

    for idx, (label, sizes) in enumerate(cluster_sizes_map.items()):
        freq: dict[int, int] = defaultdict(int)
        for sz in sizes:
            freq[sz] += 1
        xs = sorted(freq.keys())
        ys = [freq[x] for x in xs]
        ax.plot(
            xs,
            ys,
            markers[idx % len(markers)],
            color=colors[idx % len(colors)],
            lw=1.8,
            markersize=5,
            alpha=0.9,
            label=f"{label} ({len(sizes):,} clusters)",
        )

    ax.set_yscale("log")
    ax.set_title("Predicted Connected-Component Size Distribution (5,280 Documents)")
    ax.set_xlabel("Cluster Size (Documents per Component)")
    ax.set_ylabel("Number of Clusters (log scale)")
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    pdf_path = out_dir / "cluster_size_distribution.pdf"
    png_path = out_dir / "cluster_size_distribution.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return pdf_path, png_path


def plot_ablation_comparison(
    ablation_df: pl.DataFrame,
    out_dir: Path,
    preview_png: Path | None = None,
) -> Path:
    """Generate 2-panel ablation comparison PDF (metrics + systems trade-off)."""
    plt = _setup_matplotlib()
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = ablation_df.to_dicts()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4))

    # Left panel: Grouped bar chart (Dup PW Precision, Chap PW Recall, Unrelated FMR)
    short_labels = {
        "Exact_Blocking_Only": "Exact\nOnly",
        "MinHash_Only": "MinHash\nOnly",
        "TFIDF_Only": "TF-IDF\nOnly",
        "Exact + MinHash": "Exact +\nMinHash",
        "Exact + TFIDF": "Exact +\nTF-IDF",
        "All_Three_Union": "All-3\nUnion",
    }
    x = list(range(len(rows)))
    w = 0.25
    dup_p = [r["dup_pw_p"] for r in rows]
    chap_r = [r["chap_pw_r"] for r in rows]
    fmr_u = [r["fmr_unrelated"] for r in rows]

    b1 = ax1.bar([i - w for i in x], dup_p, width=w, color="#2b5c8f", label="Dup PW Precision")
    b2 = ax1.bar(x, chap_r, width=w, color="#2a9d8f", label="Chap PW Recall")
    b3 = ax1.bar([i + w for i in x], fmr_u, width=w, color="#d1495b", label="Unrelated FMR")

    for bars in (b1, b2, b3):
        for bar in bars:
            val = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.015,
                f"{val:.3f}" if val < 0.999 else "1.00",
                ha="center",
                va="bottom",
                fontsize=6.6,
                rotation=90,
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels([short_labels.get(r["arm"], r["arm"]) for r in rows], fontsize=8.5)
    ax1.set_ylim(0.0, 1.30)
    ax1.set_ylabel("Rate / Score")
    ax1.set_title("Pass-1 Ablation: Precision, Recall & False-Merge Rate")
    ax1.grid(axis="y", alpha=0.25, linestyle="--")
    ax1.legend(loc="upper center", frameon=True, ncol=3, fontsize=8.0)

    # Right panel: Runtime vs Peak Memory, marker size scaled by Total Candidates
    arm_colors = {
        "Exact_Blocking_Only": "#6c757d",
        "MinHash_Only": "#2b5c8f",
        "TFIDF_Only": "#2a9d8f",
        "Exact + MinHash": "#5c8ab8",
        "Exact + TFIDF": "#d1495b",
        "All_Three_Union": "#e9c46a",
    }
    label_offsets = {
        "Exact_Blocking_Only": (10, 18),
        "MinHash_Only": (-48, 32),
        "TFIDF_Only": (-8, -32),
        "Exact + MinHash": (10, 26),
        "Exact + TFIDF": (22, -10),
        "All_Three_Union": (-75, -24),
    }

    cands = [r["n_total_pairs"] for r in rows]
    sizes = [60 + (c / max(cands)) * 260 for c in cands]

    for r, sz in zip(rows, sizes):
        arm = r["arm"]
        rt = r["runtime_sec"]
        mem = r["peak_memory_mb"]
        ax2.scatter(
            rt,
            mem,
            s=sz,
            color=arm_colors.get(arm, "#2b5c8f"),
            edgecolors="#222222",
            linewidths=0.8,
            alpha=0.9,
            zorder=3,
        )
        dx, dy = label_offsets.get(arm, (8, 8))
        ax2.annotate(
            f"{arm}\n({r['n_total_pairs']:,} pairs)",
            (rt, mem),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=7.5,
            ha="left" if dx >= 0 else "center",
            arrowprops={"arrowstyle": "-", "color": "#666666", "lw": 0.7, "shrinkA": 0, "shrinkB": 4},
        )

    ax2.set_xlim(-0.6, 10.2)
    ax2.set_ylim(-45, 610)
    ax2.set_xlabel("Wall-Clock Runtime (s)")
    ax2.set_ylabel("Peak Traced Memory (MB)")
    ax2.set_title("Systems Trade-off (Marker Size ∝ Candidate Pairs)")
    ax2.grid(alpha=0.25, linestyle="--")

    fig.tight_layout()
    pdf_path = out_dir / "ablation_comparison.pdf"
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight")
    if preview_png is not None:
        fig.savefig(preview_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return pdf_path


def plot_descartes_hub_schematic(
    out_dir: Path,
    preview_png: Path | None = None,
) -> Path:
    """Generate a compact star-graph schematic of the Descartes hub chaining failure."""
    import math
    from matplotlib.patches import FancyBboxPatch, Ellipse

    plt = _setup_matplotlib()
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10.2, 5.8))
    ax.set_xlim(-5.1, 5.35)
    ax.set_ylim(-3.3, 3.3)
    ax.axis("off")

    # 6 merged nodes arranged on the left/top/bottom arc, 3 spared nodes on the right arc
    merged_nodes = [
        ("doc_12342b1a-3aa\nCottingham (ed., 1998)", 118),
        ("doc_b03aee8a-950\nGaukroger (ed., 1980)", 152),
        ("doc_80a0ca69-136\nGaukroger (auth., 1995)", 190),
        ("doc_7c2cf812-4eb\nWilliams (2005, Rev. ed.)", 228),
        ("doc_ef117378-e2a\nClarke (2006)", 265),
        ("doc_f7370862-94a\nDoney (ed.)", 76),
    ]
    spared_nodes = [
        ("doc_3f593b97-b95\nWilson (tr. Robles, 1990)\n[one_sided_translator]", 36),
        ("doc_d7911aa7-a92\nRodis-Lewis (tr. Sancho, 1996)\n[one_sided_translator]", 0),
        ("doc_e95fe258-625\nDicker (2013, 2nd ed.)\n[one_sided_later_edition]", -36),
    ]

    # Soft hull showing the collapsed FALSE cluster (hub + 6 merged nodes)
    hull = Ellipse(
        (-1.25, -0.05),
        width=6.05,
        height=5.45,
        facecolor="#d1495b",
        alpha=0.07,
        edgecolor="#d1495b",
        linestyle=":",
        linewidth=1.3,
        zorder=0,
    )
    ax.add_patch(hull)
    ax.text(
        -1.25,
        2.88,
        r"Collapsed into 1 TRUE_DUP component $\Rightarrow \binom{6}{2} = 15$ transitive false merges",
        ha="center",
        va="center",
        fontsize=8.5,
        color="#a32c3b",
        fontweight="bold",
    )

    hub_xy = (0.0, 0.0)
    rx, ry = 3.40, 2.12

    def draw_box(xy, text, facecolor, edgecolor, textcolor="#1a1a1a", ls="-", lw=1.2, fs=7.6, pad_x=0.72, pad_y=0.30):
        x0, y0 = xy
        patch = FancyBboxPatch(
            (x0 - pad_x, y0 - pad_y),
            2 * pad_x,
            2 * pad_y,
            boxstyle="round,pad=0.06,rounding_size=0.10",
            facecolor=facecolor,
            edgecolor=edgecolor,
            linestyle=ls,
            linewidth=lw,
            zorder=3,
        )
        ax.add_patch(patch)
        ax.text(x0, y0, text, ha="center", va="center", fontsize=fs, color=textcolor, zorder=4)

    # Draw edges and surrounding nodes
    for label, deg in merged_nodes:
        rad = math.radians(deg)
        nx, ny = rx * math.cos(rad) - 0.15, ry * math.sin(rad)
        ax.plot([hub_xy[0], nx], [hub_xy[1], ny], color="#d1495b", lw=1.7, linestyle="-", zorder=1)
        t_lbl = 0.56 if abs(math.cos(rad)) > 0.7 else 0.55
        mx, my = hub_xy[0] + t_lbl * (nx - hub_xy[0]), hub_xy[1] + t_lbl * (ny - hub_xy[1])
        ax.text(
            mx,
            my,
            "TRUE_DUP",
            fontsize=6.3,
            color="#a32c3b",
            ha="center",
            va="center",
            bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "none", "alpha": 0.9},
            zorder=2,
        )
        draw_box((nx, ny), label, facecolor="#fdf2f3", edgecolor="#d1495b", pad_x=0.86, pad_y=0.25)

    for label, deg in spared_nodes:
        rad = math.radians(deg)
        nx, ny = rx * math.cos(rad) + 0.35, ry * math.sin(rad)
        ax.plot([hub_xy[0], nx], [hub_xy[1], ny], color="#6c757d", lw=1.3, linestyle="--", zorder=1)
        t_lbl = 0.56 if abs(math.cos(rad)) > 0.8 else 0.54
        mx, my = hub_xy[0] + t_lbl * (nx - hub_xy[0]), hub_xy[1] + t_lbl * (ny - hub_xy[1])
        ax.text(
            mx,
            my,
            "DIFF_EDITION",
            fontsize=6.3,
            color="#495057",
            ha="center",
            va="center",
            bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "none", "alpha": 0.9},
            zorder=2,
        )
        draw_box(
            (nx, ny),
            label,
            facecolor="#f4f6f8",
            edgecolor="#6c757d",
            textcolor="#495057",
            ls="--",
            lw=1.0,
            fs=7.2,
            pad_x=1.08,
            pad_y=0.32,
        )

    # Center hub node on top
    draw_box(
        hub_xy,
        "Unattributed Hub\ndoc_dd755e86-51f\ntitle: \"DESCARTES\"\nauthors=[], yr=None, edn=None",
        facecolor="#fff6e5",
        edgecolor="#d9822b",
        lw=1.7,
        fs=7.6,
        pad_x=1.18,
        pad_y=0.40,
    )

    ax.set_title(
        "Transitive Chaining Failure in Group 11 (Descartes) via Exact-Title Blocking Hub",
        fontsize=11,
        pad=10,
    )
    ax.text(
        0.0,
        -2.92,
        "Note: All 36 direct pairwise edges among the 9 Group 11 books are correctly classified NON_MATCH in Pass 2; "
        "exact norm_title blocking introduces the hub.",
        ha="center",
        va="center",
        fontsize=7.6,
        color="#495057",
        style="italic",
    )

    fig.tight_layout()
    pdf_path = out_dir / "descartes_hub_schematic.pdf"
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight")
    if preview_png is not None:
        fig.savefig(preview_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return pdf_path
