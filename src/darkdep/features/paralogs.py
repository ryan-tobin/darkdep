"""Annotation-free paralog buffering features derived purely from embeddings/sequence."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_nearest_paralogs_from_embeddings(
    gene_ids: list[str],
    embeddings: np.ndarray,
    *,
    top_k: int = 3,
) -> pd.DataFrame:
    """Find top-k nearest non-self human paralogs by cosine similarity in embedding space.

    Strictly excludes self-matches so a gene never acts as its own paralog.
    """
    if len(gene_ids) != embeddings.shape[0]:
        raise ValueError("Length of gene_ids must match number of rows in embeddings.")
    if top_k < 1 or top_k >= len(gene_ids):
        raise ValueError(f"top_k must be in [1, {len(gene_ids) - 1}]. got {top_k}.")

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    normed = embeddings / norms

    sim = normed @ normed.T
    np.fill_diagonal(sim, -np.inf)

    rows: list[dict[str, object]] = []
    for i, gid in enumerate(gene_ids):
        idx = np.argpartition(sim[i], -top_k)[-top_k:]
        idx = idx[np.argsort(sim[i, idx])[::-1]]
        for rank, j in enumerate(idx, start=1):
            if j == i:
                raise AssertionError("Self-match leaked into nearest-paralog table.")
            rows.append(
                {
                    "gene_id": gid,
                    "paralog_rank": rank,
                    "paralog_gene_id": gene_ids[j],
                    "cosine_similarity": float(sim[i, j]),
                }
            )

    return pd.DataFrame(rows)
