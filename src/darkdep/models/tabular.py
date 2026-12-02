"""Leakage-free 5-fold homology-split benchmark comparing curated vs. annotation-free features."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from darkdep.evaluation.metrics import stratified_tdl_evaluation
from darkdep.splits.homology import make_homology_folds

EXPR_COLS = [
    "expr_mean",
    "expr_std",
    "expr_q10",
    "expr_q50",
    "expr_q90",
    "expr_frac_expressed",
]
SEQ_PARALOG_COLS = [
    "seq_has_paralog",
    "seq_paralog_sim",
    "seq_paralog_expr_mean",
    "seq_paralog_expr_q10",
    "seq_buffering_vuln_frac",
    "seq_expr_paralog_corr",
]
ESM_PARALOG_COLS = [
    "esm_has_paralog",
    "esm_paralog_sim",
    "esm_paralog_expr_mean",
    "esm_paralog_expr_q10",
    "esm_buffering_vuln_frac",
    "esm_expr_paralog_corr",
]
STRING_DEG_COLS = [
    "string_degree",
    "string_log1p_degree",
    "string_weighted_degree",
]


def _make_hgb(seed: int) -> Pipeline:
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            (
                "clf",
                HistGradientBoostingClassifier(
                    max_iter=200,
                    max_depth=5,
                    learning_rate=0.05,
                    min_samples_leaf=20,
                    random_state=seed,
                ),
            ),
        ]
    )


def _make_esm_linear(seed: int) -> Pipeline:
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=0.05,
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
        ]
    )


def _make_esm_context_hgb(n_esm_dims: int, n_tab_dims: int, seed: int) -> Pipeline:
    esm_idx = list(range(n_esm_dims))
    tab_idx = list(range(n_esm_dims, n_esm_dims + n_tab_dims))
    n_pca = min(64, n_esm_dims)
    pre = ColumnTransformer(
        [
            (
                "esm",
                Pipeline(
                    [
                        ("scale", StandardScaler()),
                        ("pca", PCA(n_components=n_pca, random_state=seed)),
                    ]
                ),
                esm_idx,
            ),
            ("tab", SimpleImputer(strategy="median"), tab_idx),
        ]
    )
    return Pipeline(
        [
            ("pre", pre),
            (
                "clf",
                HistGradientBoostingClassifier(
                    max_iter=200,
                    max_depth=5,
                    learning_rate=0.05,
                    min_samples_leaf=20,
                    random_state=seed,
                ),
            ),
        ]
    )


def _cross_val_oof(
    x: np.ndarray,
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    model_factory,
    *,
    shuffle_train_y: bool = False,
    seed: int = 42,
) -> np.ndarray:
    oof = np.full(len(y), np.nan, dtype=np.float64)
    rng = np.random.default_rng(seed)

    for fold_idx, (tr_idx, te_idx) in enumerate(folds):
        y_tr = y[tr_idx].copy()
        if shuffle_train_y:
            rng.shuffle(y_tr)
        model = model_factory(seed + fold_idx)
        model.fit(x[tr_idx], y_tr)
        oof[te_idx] = model.predict_proba(x[te_idx])[:, 1]
    return oof


def run_homology_benchmark(
    feat_df: pd.DataFrame,
    string_svd_df: pd.DataFrame,
    clusters_df: pd.DataFrame,
    esm_hgnc_ids: list[str],
    esm_mean: np.ndarray,
    esm_max: np.ndarray,
    *,
    task: str = "any_essential",
    n_folds: int = 5,
    n_bootstrap: int = 500,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run 5-fold MMseqs2 homology-split benchmark and return (tdl_metrics, oof_predictions)."""
    df = (
        feat_df[feat_df["passes_coverage_qc"].fillna(False)]
        .merge(string_svd_df, on="hgnc_id", how="inner")
        .merge(clusters_df.rename(columns={"gene_id": "hgnc_id"}), on="hgnc_id", how="inner")
    )

    esm_pos = {gid: i for i, gid in enumerate(esm_hgnc_ids)}
    df = df[df["hgnc_id"].isin(esm_pos)].copy()

    if task == "any_essential":
        df["y_true"] = df["dependency_class"].isin(["pan_essential", "selective"]).astype(int)
    elif task == "selective_only":
        df = df[df["dependency_class"].isin(["selective", "non_essential"])].copy()
        df["y_true"] = (df["dependency_class"] == "selective").astype(int)
    else:
        raise ValueError(f"Unknown task '{task}'. Choose 'any_essential' or 'selective_only'.")

    df = df.reset_index(drop=True)
    y = df["y_true"].to_numpy(dtype=int)
    folds = make_homology_folds(
        df["hgnc_id"].to_numpy(),
        df["cluster_id"].to_numpy(),
        y=y,
        n_folds=n_folds,
        seed=seed,
    )

    # Align ESM-2 embeddings to filtered dataframe
    row_idx = [esm_pos[gid] for gid in df["hgnc_id"]]
    x_esm = np.hstack([esm_mean[row_idx], esm_max[row_idx]]).astype(np.float32)

    svd_cols = [c for c in df.columns if c.startswith("string_svd_")]
    x_string = df[STRING_DEG_COLS + svd_cols].to_numpy(dtype=np.float32)
    x_expr = df[EXPR_COLS].to_numpy(dtype=np.float32)
    x_expr_seq = df[EXPR_COLS + SEQ_PARALOG_COLS].to_numpy(dtype=np.float32)
    x_tab_esm = df[EXPR_COLS + ESM_PARALOG_COLS].to_numpy(dtype=np.float32)
    x_esm_ctx = np.hstack([x_esm, x_tab_esm]).astype(np.float32)

    specs = [
        ("string_ppi", x_string, _make_hgb, False),
        ("expr_only", x_expr, _make_hgb, False),
        ("expr_seq_paralog", x_expr_seq, _make_hgb, False),
        ("esm2_only", x_esm, _make_esm_linear, False),
        (
            "esm2_expr_paralog",
            x_esm_ctx,
            lambda s: _make_esm_context_hgb(x_esm.shape[1], x_tab_esm.shape[1], s),
            False,
        ),
        (
            "label_shuffle_control",
            x_esm_ctx,
            lambda s: _make_esm_context_hgb(x_esm.shape[1], x_tab_esm.shape[1], s),
            True,
        ),
    ]

    oof_df = df[["hgnc_id", "symbol", "tdl", "dependency_class", "cluster_id", "y_true"]].copy()
    metric_frames: list[pd.DataFrame] = []

    for model_name, x_mat, factory, shuffle_y in specs:
        scores = _cross_val_oof(x_mat, y, folds, factory, shuffle_train_y=shuffle_y, seed=seed)
        oof_df[f"score_{model_name}"] = scores

        tdl_eval = stratified_tdl_evaluation(
            oof_df,
            y_true_col="y_true",
            y_score_col=f"score_{model_name}",
            tdl_col="tdl",
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        tdl_eval.insert(0, "model", model_name)
        tdl_eval.insert(0, "task", task)
        metric_frames.append(tdl_eval)

    return pd.concat(metric_frames, ignore_index=True), oof_df
