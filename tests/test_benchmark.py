"""End-to-end synthetic smoke test for the homology-split benchmark and negative control."""

import numpy as np
import pandas as pd

from darkdep.models.tabular import (
    ESM_PARALOG_COLS,
    EXPR_COLS,
    SEQ_PARALOG_COLS,
    STRING_DEG_COLS,
    run_homology_benchmark,
)


def test_homology_benchmark_smoke_and_negative_control() -> None:
    rng = np.random.default_rng(42)
    n_genes = 120
    hgnc_ids = [f"HGNC:{i}" for i in range(n_genes)]
    clusters = pd.DataFrame(
        {"cluster_id": [f"C{i // 3}" for i in range(n_genes)], "gene_id": hgnc_ids}
    )
    tdls = ["Tclin", "Tchem", "Tbio", "Tdark"] * (n_genes // 4)
    y_bin = np.array([1 if (i // 3) % 3 == 0 else 0 for i in range(n_genes)])
    dep_cls = ["selective" if yi == 1 else "non_essential" for yi in y_bin]

    feat = pd.DataFrame(
        {
            "hgnc_id": hgnc_ids,
            "symbol": [f"G{i}" for i in range(n_genes)],
            "tdl": tdls,
            "dependency_class": dep_cls,
            "passes_coverage_qc": True,
        }
    )
    for col in EXPR_COLS + SEQ_PARALOG_COLS + ESM_PARALOG_COLS + STRING_DEG_COLS:
        feat[col] = rng.normal(size=n_genes) + 0.8 * y_bin

    svd_df = pd.DataFrame(
        {"hgnc_id": hgnc_ids, **{f"string_svd_{k}": rng.normal(size=n_genes) for k in range(4)}}
    )
    esm_mean = rng.normal(size=(n_genes, 16)).astype(np.float32) + 0.6 * y_bin[:, None]
    esm_max = rng.normal(size=(n_genes, 16)).astype(np.float32) + 0.4 * y_bin[:, None]

    metrics, oof = run_homology_benchmark(
        feat_df=feat,
        string_svd_df=svd_df,
        clusters_df=clusters,
        esm_hgnc_ids=hgnc_ids,
        esm_mean=esm_mean,
        esm_max=esm_max,
        task="selective_only",
        n_folds=3,
        n_bootstrap=50,
        seed=42,
    )

    assert len(oof) == n_genes
    assert not oof["score_esm2_expr_paralog"].isna().any()

    real_auroc = metrics[metrics["model"] == "esm2_expr_paralog"]["auroc"].mean()
    ctrl_auroc = metrics[metrics["model"] == "label_shuffle_control"]["auroc"].mean()
    assert real_auroc > 0.75
    assert 0.30 < ctrl_auroc < 0.70
