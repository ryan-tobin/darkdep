"""PyTorch Protein x Lineage Context dual-encoder for tumor-type-specific dependency prediction."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


class ProteinContextDualEncoder(nn.Module):
    """Dual-branch interaction network combining static protein embeddings with lineage context.

    Computes a multiplicative (Hadamard) + concatenated fusion of protein and lineage-context
    embeddings so the model can learn which protein families become vulnerable under specific
    tumor-lineage expression and paralog-silencing states.
    """

    def __init__(
            self,
            protein_dim: int,
            context_dim: int,
            *,
            hidden_dim: int = 128,
            dropout: float = 0.40,
            use_protein: bool = True,
    ) -> None:
        super().__init__()
        self.use_protein = use_protein

        self.ctx_encoder = nn.Sequential(
            nn.Linear(context_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        if use_protein:
            self.prot_encoder = nn.Sequential(
                nn.Linear(protein_dim, hidden_dim * 2),
                nn.LayerNorm(hidden_dim * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            )
            fusion_dim = hidden_dim * 3
        else:
            self.prot_encoder = None 
            fusion_dim = hidden_dim

        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.dep_head = nn.Linear(hidden_dim, 1)
        self.chronos_head = nn.Linear(hidden_dim, 1)

    def forward(
            self,
            x_prot: torch.Tensor,
            x_ctx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h_ctx = self.ctx_encoder(x_ctx)
        if self.use_protein and self.prot_encoder is not None:
            h_prot = self.prot_encoder(x_prot)
            h = torch.cat([h_prot, h_ctx, h_prot * h_ctx], dim=-1)
        else:
            h = h_ctx 
        fused = self.fusion(h) + h_ctx
        return self.dep_head(fused).squeeze(-1), self.chronos_head(fused).squeeze(-1)

def train_and_predict_fold(
    x_prot_tr: np.ndarray,
    x_ctx_tr: np.ndarray,
    y_bin_tr: np.ndarray,
    y_reg_tr: np.ndarray,
    x_prot_te: np.ndarray,
    x_ctx_te: np.ndarray,
    *,
    use_protein: bool = True,
    hidden_dim: int = 128,
    epochs: int = 12,
    batch_size: int = 1024,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    seed: int = 42,
    device: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Train one homology fold using GPU-resident tensor batching and return (probs, reg_pred)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    # Fold-only standardization (zero leakage)
    ctx_med = np.nanmedian(x_ctx_tr, axis=0)
    ctx_med = np.where(np.isfinite(ctx_med), ctx_med, 0.0)
    x_ctx_tr = np.where(np.isnan(x_ctx_tr), ctx_med, x_ctx_tr)
    x_ctx_te = np.where(np.isnan(x_ctx_te), ctx_med, x_ctx_te)

    ctx_mean = x_ctx_tr.mean(axis=0)
    ctx_std = np.where(x_ctx_tr.std(axis=0) > 1e-6, x_ctx_tr.std(axis=0), 1.0)
    x_ctx_tr = ((x_ctx_tr - ctx_mean) / ctx_std).astype(np.float32)
    x_ctx_te = ((x_ctx_te - ctx_mean) / ctx_std).astype(np.float32)

    prot_mean = x_prot_tr.mean(axis=0)
    prot_std = np.where(x_prot_tr.std(axis=0) > 1e-6, x_prot_tr.std(axis=0), 1.0)
    x_prot_tr = ((x_prot_tr - prot_mean) / prot_std).astype(np.float32)
    x_prot_te = ((x_prot_te - prot_mean) / prot_std).astype(np.float32)

    # Move fold tensors directly onto GPU once (eliminates Python DataLoader overhead)
    t_prot_tr = torch.from_numpy(x_prot_tr).to(dev)
    t_ctx_tr = torch.from_numpy(x_ctx_tr).to(dev)
    t_y_bin = torch.from_numpy(y_bin_tr.astype(np.float32)).to(dev)
    t_y_reg = torch.from_numpy(y_reg_tr.astype(np.float32)).to(dev)

    model = ProteinContextDualEncoder(
        protein_dim=x_prot_tr.shape[1],
        context_dim=x_ctx_tr.shape[1],
        hidden_dim=hidden_dim,
        use_protein=use_protein,
    ).to(dev)

    pos_rate = float(np.clip(y_bin_tr.mean(), 1e-4, 1.0 - 1e-4))
    pos_weight = torch.tensor([(1.0 - pos_rate) / pos_rate], dtype=torch.float32, device=dev)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    huber = nn.HuberLoss(delta=0.5)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    n_tr = len(y_bin_tr)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n_tr, device=dev)
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad()
            logits, reg_pred = model(t_prot_tr[idx], t_ctx_tr[idx])
            loss = bce(logits, t_y_bin[idx]) + huber(reg_pred, t_y_reg[idx])
            loss.backward()
            opt.step()

    model.eval()
    probs_out: list[np.ndarray] = []
    reg_out: list[np.ndarray] = []
    n_te = len(x_ctx_te)
    with torch.inference_mode():
        for start in range(0, n_te, 4096):
            bp = torch.from_numpy(x_prot_te[start : start + 4096]).to(dev)
            bc = torch.from_numpy(x_ctx_te[start : start + 4096]).to(dev)
            logits, reg_pred = model(bp, bc)
            probs_out.append(torch.sigmoid(logits).cpu().numpy())
            reg_out.append(reg_pred.cpu().numpy())

    return np.concatenate(probs_out), np.concatenate(reg_out)