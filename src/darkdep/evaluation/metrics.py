"""Evaluation metrics, Pharos TDL stratification, and bootstrap confidence intervals."""

from __future__ import annotations

from typing import cast

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score


def compute_binary_metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    """Compute AUROC and AUPRC safely (returns NaN if only one class is present)."""
    y_t = np.asarray(y_true, dtype=int)
    y_s = np.asarray(y_score, dtype=float)
    if len(np.unique(y_t)) < 2:
        return {"auroc": float("nan"), "auprc": float("nan")}
    return {
        "auroc": float(roc_auc_score(y_t, y_s)),
        "auprc": float(average_precision_score(y_t, y_s)),
    }


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute Spearman rank correlation and RMSE for continuous Chronos scores."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    if len(y_t) < 3 or np.std(y_t) == 0 or np.std(y_p) == 0:
        rho = float("nan")
    else:
        rho = float(cast(tuple[float, float], spearmanr(y_t, y_p))[0])
    rmse = float(np.sqrt(np.mean((y_t - y_p) ** 2))) if len(y_t) > 0 else float("nan")
    return {"spearman_rho": rho, "rmse": rmse}


def stratified_tdl_evaluation(
    df: pd.DataFrame,
    *,
    y_true_col: str,
    y_score_col: str,
    tdl_col: str = "tdl",
    tdl_order: list[str] | None = None,
    n_bootstrap: int = 500,
    seed: int = 42,
) -> pd.DataFrame:
    """Evaluate AUROC and AUPRC stratified by Pharos TDL with bootstrap 95% CIs."""
    order = tdl_order or ["Tclin", "Tchem", "Tbio", "Tdark"]
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []

    for stratum in order:
        sub = df[df[tdl_col] == stratum]
        y_t = sub[y_true_col].to_numpy(dtype=int)
        y_s = sub[y_score_col].to_numpy(dtype=float)
        n = len(sub)
        n_pos = int(np.sum(y_t == 1))
        point = compute_binary_metrics(y_t, y_s)

        boot_auroc: list[float] = []
        boot_auprc: list[float] = []
        if n >= 5 and n_pos >= 1 and n_pos < n:
            for _ in range(n_bootstrap):
                idx = rng.integers(0, n, size=n)
                m = compute_binary_metrics(y_t[idx], y_s[idx])
                if np.isfinite(m["auroc"]):
                    boot_auroc.append(m["auroc"])
                if np.isfinite(m["auprc"]):
                    boot_auprc.append(m["auprc"])

        nan = float("nan")
        rows.append(
            {
                "tdl": stratum,
                "n": n,
                "n_pos": n_pos,
                "auroc": point["auroc"],
                "auroc_ci_lo": float(np.percentile(boot_auroc, 2.5)) if boot_auroc else nan,
                "auroc_ci_hi": float(np.percentile(boot_auroc, 97.5)) if boot_auroc else nan,
                "auprc": point["auprc"],
                "auprc_ci_lo": float(np.percentile(boot_auprc, 2.5)) if boot_auprc else nan,
                "auprc_ci_hi": float(np.percentile(boot_auprc, 97.5)) if boot_auprc else nan,
            }
        )
    return pd.DataFrame(rows)
