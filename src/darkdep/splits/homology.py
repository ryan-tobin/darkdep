"""Homology-clustered cross-validation splits (e.g., MMseqs2 <=30% identity clusters)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold


def load_mmseqs_clusters(tsv_path: Path | str) -> pd.DataFrame:
    """Load an MMseqs2 cluster TSV (two columns: cluster_rep, member_id)."""
    df = pd.read_csv(
        tsv_path,
        sep="\t",
        header=None,
        names=["cluster_id", "gene_id"],
        dtype=str,
    )
    if df["gene_id"].duplicated().any():
        raise ValueError("Duplicate gene_id entries found in MMseqs2 cluster file.")
    return df


def make_homology_folds(
    gene_ids: np.ndarray | pd.Series,
    cluster_ids: np.ndarray | pd.Series,
    *,
    y: np.ndarray | pd.Series | None = None,
    n_folds: int = 5,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate leakage-free train/test index pairs grouped by protein homology cluster."""
    gene_arr = np.asarray(gene_ids)
    cluster_arr = np.asarray(cluster_ids)
    if len(gene_arr) != len(cluster_arr):
        raise ValueError("gene_ids and cluster_ids must have identical length.")

    if y is not None:
        splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        folds = list(splitter.split(gene_arr, np.asarray(y), groups=cluster_arr))
    else:
        splitter = GroupKFold(n_splits=n_folds)
        folds = list(splitter.split(gene_arr, groups=cluster_arr))

    assert_no_cluster_leakage(cluster_arr, folds)
    return folds


def assert_no_cluster_leakage(
    cluster_ids: np.ndarray | pd.Series,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> None:
    """Assert zero homology cluster overlap between train and test in every fold."""
    clusters = np.asarray(cluster_ids)
    for fold_idx, (train_idx, test_idx) in enumerate(folds):
        train_clusters = set(clusters[train_idx].tolist())
        test_clusters = set(clusters[test_idx].tolist())
        overlap = train_clusters & test_clusters
        if overlap:
            raise AssertionError(
                f"Homology leakage detected in fold {fold_idx}: {len(overlap)} shared clusters."
            )
