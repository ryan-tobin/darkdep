"""Anti-leakage tests for homology splits, double cold-start splits, and paralog lookup."""

import numpy as np
import pytest

from darkdep.features.paralogs import compute_nearest_paralogs_from_embeddings
from darkdep.splits.homology import assert_no_cluster_leakage, make_homology_folds
from darkdep.splits.lineage import make_double_cold_start_split, make_leave_lineage_out_splits


def test_homology_folds_have_zero_cluster_leakage() -> None:
    gene_ids = np.array([f"G{i}" for i in range(60)])
    # 15 clusters of 4 paralogs each
    cluster_ids = np.array([f"C{i // 4}" for i in range(60)])
    y = np.array([1 if (i // 4) % 3 == 0 else 0 for i in range(60)])

    folds = make_homology_folds(gene_ids, cluster_ids, y=y, n_folds=5, seed=42)
    assert len(folds) == 5
    assert_no_cluster_leakage(cluster_ids, folds)

    # Confirm detector catches deliberate leakage
    bad_folds = [(np.array([0, 1, 2]), np.array([3, 4, 5]))]
    with pytest.raises(AssertionError, match="Homology leakage"):
        assert_no_cluster_leakage(cluster_ids, bad_folds)


def test_double_cold_start_has_zero_cluster_and_lineage_overlap() -> None:
    clusters = np.array(["C1", "C1", "C2", "C2", "C3", "C3"])
    lineages = np.array(["Lung", "Brain", "Lung", "Brain", "Lung", "Brain"])

    train_idx, test_idx = make_double_cold_start_split(
        clusters,
        lineages,
        held_out_clusters={"C3"},
        held_out_lineages={"Brain"},
    )
    assert list(test_idx) == [5]  # (C3, Brain)
    assert set(clusters[train_idx]) == {"C1", "C2"}
    assert set(lineages[train_idx]) == {"Lung"}

    llo = make_leave_lineage_out_splits(lineages)
    assert len(llo) == 2


def test_nearest_paralogs_strictly_excludes_self() -> None:
    rng = np.random.default_rng(7)
    gene_ids = [f"G{i}" for i in range(10)]
    emb = rng.normal(size=(10, 16))
    # Make G1 nearly identical to G0
    emb[1] = emb[0] + 1e-3

    df = compute_nearest_paralogs_from_embeddings(gene_ids, emb, top_k=2)
    assert len(df) == 20
    assert (df["gene_id"] != df["paralog_gene_id"]).all()
    top_for_g0 = df[(df["gene_id"] == "G0") & (df["paralog_rank"] == 1)]["paralog_gene_id"].iloc[0]
    assert top_for_g0 == "G1"
