"""Leave-lineage-out and double cold-start (unseen cluster x unseen lineage) splits."""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_leave_lineage_out_splits(
    lineages: np.ndarray | pd.Series,
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Hold out each unique tumor lineage as a test set."""
    lin_arr = np.asarray(lineages)
    unique_lineages = sorted(pd.unique(lin_arr).tolist())
    splits: list[tuple[str, np.ndarray, np.ndarray]] = []
    for lin in unique_lineages:
        test_idx = np.flatnonzero(lin_arr == lin)
        train_idx = np.flatnonzero(lin_arr != lin)
        splits.append((str(lin), train_idx, test_idx))
    return splits


def make_double_cold_start_split(
    gene_clusters: np.ndarray | pd.Series,
    lineages: np.ndarray | pd.Series,
    *,
    held_out_clusters: set[str],
    held_out_lineages: set[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Return (train_idx, test_idx) where test pairs have BOTH unseen cluster AND unseen lineage.

    Pairs sharing either a held-out cluster or a held-out lineage (but not both) are
    exlcuded from training so no gene-cluster or lineage signal leaks into the test fold.
    """
    c_arr = np.asarray(gene_clusters, dtype=str)
    l_arr = np.asarray(lineages, dtype=str)
    if len(c_arr) != len(l_arr):
        raise ValueError("gene_clusters and lineages must have identical length.")

    in_test_cluster = np.isin(c_arr, list(held_out_clusters))
    in_test_lineage = np.isin(l_arr, list(held_out_lineages))

    test_idx = np.flatnonzero(in_test_cluster & in_test_lineage)
    train_idx = np.flatnonzero(~in_test_cluster & ~in_test_lineage)

    if set(c_arr[train_idx]) & set(c_arr[test_idx]):
        raise AssertionError("Cluster leakage in double cold-start split.")
    if set(l_arr[train_idx]) & set(l_arr[test_idx]):
        raise AssertionError("Lineage leakage in double cold-start split.")
    return train_idx, test_idx
