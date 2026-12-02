"""Tests for TDL-stratified evaluation metrics and bootstrap confidence intervals."""

import numpy as np
import pandas as pd

from darkdep.evaluation.metrics import compute_regression_metrics, stratified_tdl_evaluation


def test_stratified_tdl_evaluation_deterministic() -> None:
    rng = np.random.default_rng(42)
    rows = []
    for tdl, signal in [("Tclin", 2.0), ("Tchem", 1.5), ("Tbio", 1.0), ("Tdark", 0.8)]:
        y = np.array([0] * 30 + [1] * 10)
        scores = rng.normal(loc=0.0, scale=1.0, size=40) + signal * y
        for yi, si in zip(y, scores, strict=True):
            rows.append({"tdl": tdl, "y_true": yi, "y_score": si})
    df = pd.DataFrame(rows)

    res1 = stratified_tdl_evaluation(
        df, y_true_col="y_true", y_score_col="y_score", n_bootstrap=100, seed=42
    )
    res2 = stratified_tdl_evaluation(
        df, y_true_col="y_true", y_score_col="y_score", n_bootstrap=100, seed=42
    )

    pd.testing.assert_frame_equal(res1, res2)
    assert list(res1["tdl"]) == ["Tclin", "Tchem", "Tbio", "Tdark"]
    assert (res1["auroc"] > 0.6).all()
    assert (res1["auroc_ci_lo"] <= res1["auroc"]).all()
    assert (res1["auroc"] <= res1["auroc_ci_hi"]).all()


def test_regression_metrics() -> None:
    y = np.array([-1.0, -0.5, 0.0, 0.1])
    m = compute_regression_metrics(y, y)
    assert np.isclose(m["spearman_rho"], 1.0)
    assert np.isclose(m["rmse"], 0.0)
