"""Paper-grade statistical tests: paired bootstrap p-values,
 homology leakage audit, and confounders."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from darkdep.evaluation.metrics import stratified_tdl_evaluation
from darkdep.models.tabular import (
    ESM_PARALOG_COLS,
    EXPR_COLS,
    SEQ_PARALOG_COLS,
    STRING_DEG_COLS,
    _cross_val_oof,
    _make_esm_context_hgb,
    _make_esm_linear,
    _make_hgb,
)


def paired_bootstrap_comparison(
    df: pd.DataFrame,
    *,
    y_true_col: str,
    score_a_col: str,
    score_b_col: str,
    group_col: str | None = None,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired (optionally gene-clustered) bootstrap test of Model A 
    minus Model B (AUROC & AUPRC)."""
    rng = np.random.default_rng(seed)
    y = df[y_true_col].to_numpy(dtype=int)
    sa = df[score_a_col].to_numpy(dtype=float)
    sb = df[score_b_col].to_numpy(dtype=float)

    auroc_a = float(roc_auc_score(y, sa))
    auroc_b = float(roc_auc_score(y, sb))
    auprc_a = float(average_precision_score(y, sa))
    auprc_b = float(average_precision_score(y, sb))

    # Pre-group row indices for fast gene-clustered resampling
    if group_col is not None:
        grouped = [grp.index.to_numpy() for _, grp in df.groupby(group_col, sort=False)]
        # Map to 0..N-1 positional indices
        pos_map = {idx: pos for pos, idx in enumerate(df.index)}
        clusters = [np.array([pos_map[i] for i in arr], dtype=np.int64) for arr in grouped]
        n_units = len(clusters)
    else:
        clusters = None
        n_units = len(df)

    d_auroc: list[float] = []
    d_auprc: list[float] = []
    for _ in range(n_bootstrap):
        if clusters is not None:
            sampled = rng.integers(0, n_units, size=n_units)
            idx = np.concatenate([clusters[i] for i in sampled])
        else:
            idx = rng.integers(0, n_units, size=n_units)
        yi = y[idx]
        if len(np.unique(yi)) < 2:
            continue
        d_auroc.append(float(roc_auc_score(yi, sa[idx]) - roc_auc_score(yi, sb[idx])))
        d_auprc.append(
            float(average_precision_score(yi, sa[idx]) - average_precision_score(yi, sb[idx]))
        )

    da = np.asarray(d_auroc)
    dp = np.asarray(d_auprc)
    p_auroc = float(2.0 * min(np.mean(da <= 0.0), np.mean(da >= 0.0)))
    p_auprc = float(2.0 * min(np.mean(dp <= 0.0), np.mean(dp >= 0.0)))

    return {
        "auroc_a": auroc_a,
        "auroc_b": auroc_b,
        "delta_auroc": auroc_a - auroc_b,
        "delta_auroc_ci_lo": float(np.percentile(da, 2.5)),
        "delta_auroc_ci_hi": float(np.percentile(da, 97.5)),
        "p_auroc": max(p_auroc, 1.0 / (n_bootstrap + 1)),
        "auprc_a": auprc_a,
        "auprc_b": auprc_b,
        "delta_auprc": auprc_a - auprc_b,
        "delta_auprc_ci_lo": float(np.percentile(dp, 2.5)),
        "delta_auprc_ci_hi": float(np.percentile(dp, 97.5)),
        "p_auprc": max(p_auprc, 1.0 / (n_bootstrap + 1)),
    }


def run_random_split_audit(
    feat_df: pd.DataFrame,
    string_svd_df: pd.DataFrame,
    clusters_df: pd.DataFrame,
    esm_hgnc_ids: list[str],
    esm_mean: np.ndarray,
    esm_max: np.ndarray,
    *,
    task: str = "selective_only",
    n_folds: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Run naive random StratifiedKFold on the exact same gene set to measure homology leakage."""
    df = (
        feat_df[feat_df["passes_coverage_qc"].fillna(False)]
        .merge(string_svd_df, on="hgnc_id", how="inner")
        .merge(clusters_df.rename(columns={"gene_id": "hgnc_id"}), on="hgnc_id", how="inner")
    )
    esm_pos = {gid: i for i, gid in enumerate(esm_hgnc_ids)}
    df = df[df["hgnc_id"].isin(esm_pos)].copy()

    if task == "any_essential":
        df["y_true"] = df["dependency_class"].isin(["pan_essential", "selective"]).astype(int)
    else:
        df = df[df["dependency_class"].isin(["selective", "non_essential"])].copy()
        df["y_true"] = (df["dependency_class"] == "selective").astype(int)

    df = df.reset_index(drop=True)
    y = df["y_true"].to_numpy(dtype=int)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = list(skf.split(df["hgnc_id"].to_numpy(), y))

    # Measure exact fraction of test genes whose 30%-homology cluster appeared in train
    leak_fracs = []
    c_arr = df["cluster_id"].to_numpy()
    for tr_idx, te_idx in folds:
        tr_c = set(c_arr[tr_idx].tolist())
        leaked = np.mean([c in tr_c for c in c_arr[te_idx]])
        leak_fracs.append(float(leaked))
    mean_leak_frac = float(np.mean(leak_fracs))

    row_idx = [esm_pos[gid] for gid in df["hgnc_id"]]
    x_esm = np.hstack([esm_mean[row_idx], esm_max[row_idx]]).astype(np.float32)
    svd_cols = [c for c in df.columns if c.startswith("string_svd_")]
    x_string = df[STRING_DEG_COLS + svd_cols].to_numpy(dtype=np.float32)
    x_expr_seq = df[EXPR_COLS + SEQ_PARALOG_COLS].to_numpy(dtype=np.float32)
    x_tab_esm = df[EXPR_COLS + ESM_PARALOG_COLS].to_numpy(dtype=np.float32)
    x_esm_ctx = np.hstack([x_esm, x_tab_esm]).astype(np.float32)

    specs = [
        ("string_ppi", x_string, _make_hgb),
        ("expr_seq_paralog", x_expr_seq, _make_hgb),
        ("esm2_only", x_esm, _make_esm_linear),
        (
            "esm2_expr_paralog",
            x_esm_ctx,
            lambda s: _make_esm_context_hgb(x_esm.shape[1], x_tab_esm.shape[1], s),
        ),
    ]

    frames: list[pd.DataFrame] = []
    for name, x_mat, factory in specs:
        scores = _cross_val_oof(x_mat, y, folds, factory, seed=seed)
        tmp = df[["tdl", "y_true"]].copy()
        tmp["score"] = scores
        ev = stratified_tdl_evaluation(
            tmp, y_true_col="y_true", y_score_col="score", tdl_col="tdl", n_bootstrap=0
        ) if False else stratified_tdl_evaluation(
            tmp, y_true_col="y_true", y_score_col="score", tdl_col="tdl", n_bootstrap=0
        )
        ev.insert(0, "model", name)
        ev.insert(0, "split", "random_5fold")
        ev["pct_test_genes_homolog_leaked"] = round(100.0 * mean_leak_frac, 1)
        frames.append(ev)
    return pd.concat(frames, ignore_index=True)


def run_confounder_control(
    oof_df: pd.DataFrame,
    feat_df: pd.DataFrame,
    seq_df: pd.DataFrame,
    *,
    score_col: str,
    tdl_filter: str = "Tdark",
    seed: int = 42,
) -> dict[str, float]:
    """Compare AUROC of covariates alone (log seq_len + expr_mean) vs. covariates + model score."""
    merged = (
        oof_df[oof_df["tdl"] == tdl_filter]
        .merge(feat_df[["hgnc_id", "expr_mean"]], on="hgnc_id", how="inner")
        .merge(seq_df[["hgnc_id", "seq_len"]], on="hgnc_id", how="inner")
        .dropna(subset=["expr_mean", "seq_len", score_col, "y_true"])
        .reset_index(drop=True)
    )
    y = merged["y_true"].to_numpy(dtype=int)
    x_cov = np.column_stack(
        [np.log1p(merged["seq_len"].to_numpy(dtype=float)), 
         merged["expr_mean"].to_numpy(dtype=float)]
    )
    x_full = np.column_stack([x_cov, merged[score_col].to_numpy(dtype=float)])

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    pred_cov = np.zeros(len(y), dtype=float)
    pred_full = np.zeros(len(y), dtype=float)
    for tr, te in skf.split(x_cov, y):
        sc1 = StandardScaler()
        m1 = LogisticRegression(max_iter=500, random_state=seed)
        m1.fit(sc1.fit_transform(x_cov[tr]), y[tr])
        pred_cov[te] = m1.predict_proba(sc1.transform(x_cov[te]))[:, 1]

        sc2 = StandardScaler()
        m2 = LogisticRegression(max_iter=500, random_state=seed)
        m2.fit(sc2.fit_transform(x_full[tr]), y[tr])
        pred_full[te] = m2.predict_proba(sc2.transform(x_full[te]))[:, 1]

    return {
        "n_genes": float(len(y)),
        "auroc_covariates_only": float(roc_auc_score(y, pred_cov)),
        "auroc_covariates_plus_model": float(roc_auc_score(y, pred_full)),
        "auroc_lift_beyond_covariates": float(
            roc_auc_score(y, pred_full) - roc_auc_score(y, pred_cov)
        ),
    }