"""Pass 3: Connected components (HW4 label_step) and deterministic representative selection."""

from __future__ import annotations

import polars as pl


def label_step(labels: pl.LazyFrame, edges: pl.LazyFrame) -> pl.LazyFrame:
    """Update every document's component label using its neighbors (from HW4).

    Args:
        labels: LazyFrame with ``id`` (String), ``component`` (String).
        edges: LazyFrame with ``src`` (String), ``dst`` (String) in both directions.
    Returns:
        LazyFrame with updated ``id`` (String), ``component`` (String).
    """
    messages = edges.join(labels, left_on="src", right_on="id").select(
        pl.col("dst").alias("id"),
        pl.col("component"),
    )
    return (
        pl.concat([labels, messages], parallel=True)
        .group_by("id")
        .agg(pl.col("component").min())
    )


def connected_components(
    classified_pairs: pl.DataFrame,
    all_doc_ids: list[str],
    allowed_labels: set[str],
) -> tuple[pl.DataFrame, int]:
    """Run HW4's local convergence loop on edges filtered to ``allowed_labels``.

    Returns ``(components_df, num_updates)`` where ``components_df`` maps every
    ``document_id`` in ``all_doc_ids`` to its converged ``component`` ID.
    """
    filtered = classified_pairs.filter(pl.col("edge_label").is_in(sorted(allowed_labels)))

    if filtered.height == 0:
        singleton_df = pl.DataFrame(
            {
                "document_id": pl.Series(all_doc_ids, dtype=pl.String),
                "component": pl.Series(all_doc_ids, dtype=pl.String),
            }
        )
        return singleton_df, 0

    forward = filtered.select("src", "dst")
    reverse = forward.select(
        pl.col("dst").alias("src"),
        pl.col("src").alias("dst"),
    )
    bidir_edges = pl.concat([forward, reverse]).unique().lazy()

    labels = (
        bidir_edges.select(pl.col("src").alias("id"))
        .unique()
        .with_columns(pl.col("id").alias("component"))
        .collect()
        .sort("id")
    )

    local_updates = 0
    while True:
        updated = label_step(labels.lazy(), bidir_edges).collect().sort("id")
        local_updates += 1
        if updated.equals(labels):
            labels = updated
            break
        labels = updated

    # Include unmatched documents as singleton components (component == document_id).
    all_df = pl.DataFrame({"document_id": pl.Series(all_doc_ids, dtype=pl.String)})
    full_labels = (
        all_df.join(
            labels.rename({"id": "document_id"}),
            on="document_id",
            how="left",
        )
        .with_columns(
            pl.coalesce([pl.col("component"), pl.col("document_id")]).alias("component")
        )
        .sort("document_id")
    )
    return full_labels, local_updates


def select_representatives(
    df: pl.DataFrame,
    components_df: pl.DataFrame,
) -> pl.DataFrame:
    """Select one deterministic representative per component by metadata completeness.

    Preference order within each component:
      1. Highest ``completeness_score`` (most non-null/non-empty metadata fields).
      2. Filename without ``"copy"`` or duplicate ``"(1)"`` / ``"(2)"`` suffixes.
      3. Shorter ``pdf_name`` (more canonical filename) and lexicographically smallest ``document_id``.
    """
    joined = df.join(components_df, on="document_id", how="inner")

    ranked = joined.with_columns(
        pl.col("pdf_name")
        .str.to_lowercase()
        .str.contains(r"(?:\(\d+\)|copy)")
        .alias("_is_copy_name"),
        pl.col("pdf_name").str.len_chars().alias("_pdf_len"),
    ).sort(
        by=["component", "completeness_score", "_is_copy_name", "_pdf_len", "document_id"],
        descending=[False, True, False, False, False],
    )

    return (
        ranked.group_by("component", maintain_order=True)
        .first()
        .drop(["_is_copy_name", "_pdf_len"])
    )
