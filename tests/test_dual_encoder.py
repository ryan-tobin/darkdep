"""CPU unit tests for the Protein x Lineage Context dual-encoder."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from darkdep.models.dual_encoder import train_and_predict_fold  # noqa: E402


def test_dual_encoder_trains_and_learns_interaction_signal() -> None:
    rng = np.random.default_rng(42)
    n_tr, n_te = 600, 120
    x_prot_tr = rng.normal(size=(n_tr, 4)).astype(np.float32)
    x_ctx_tr = rng.normal(size=(n_tr, 4)).astype(np.float32)
    # Interaction signal between protein feature 0 and lineage context feature 0
    signal_tr = x_prot_tr[:, 0] * x_ctx_tr[:, 0]
    y_bin_tr = (signal_tr > 0).astype(int)
    y_reg_tr = (-0.5 * y_bin_tr).astype(np.float32)

    x_prot_te = rng.normal(size=(n_te, 4)).astype(np.float32)
    x_ctx_te = rng.normal(size=(n_te, 4)).astype(np.float32)
    y_bin_te = ((x_prot_te[:, 0] * x_ctx_te[:, 0]) > 0).astype(int)

    probs, reg = train_and_predict_fold(
        x_prot_tr,
        x_ctx_tr,
        y_bin_tr,
        y_reg_tr,
        x_prot_te,
        x_ctx_te,
        use_protein=True,
        hidden_dim=32,
        epochs=25,
        batch_size=32,
        lr=3e-3,
        device="cpu",
    )
    assert probs.shape == (n_te,)
    assert reg.shape == (n_te,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    # Should cleanly learn the multiplicative interaction
    acc = float(np.mean((probs >= 0.5) == y_bin_te))
    assert acc > 0.75