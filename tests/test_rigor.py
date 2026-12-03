"""
Unit tests for paired bootstrap
significance testing.
"""

import numpy as np
import pandas as pd

from darkdep.evaluation.rigor import paired_bootstrap_comparison


def test_paired_bootstrap_detects_stronger_model() -> None:
    rng = np.random.default_rng(42)
    y = np.array([0] * 100 + [1] * 50)
    sa = rng.normal(size=150) + 1.8 * y
    sb = rng.normal(size=150) + 0.4 * y
    df = pd.DataFrame({"y": y, "a": sa, "b": sb, "gene": [f"G{i // 3}" for i in range(150)]})

    res = paired_bootstrap_comparison(
        df, y_true_col="y", score_a_col="a", score_b_col="b", group_col="gene", n_bootstrap=300
    )
    assert res["delta_auroc"] > 0.15
    assert res["p_auroc"] < 0.05
    assert res["delta_auprc"] > 0.15