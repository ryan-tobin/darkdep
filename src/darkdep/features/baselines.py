"""Curated network baselines (STRING v12.0 PPI degree and spectral SVD embeddings)."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD

from darkdep.data.mapping import CanonicalGeneMapper


def build_string_ppi_features(
    info_gz: Path | str,
    links_gz: Path | str,
    canonical_hgnc_ids: list[str],
    mapper: CanonicalGeneMapper,
    *,
    min_score: int = 700,
    svd_dim: int = 32,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute STRING PPI degree stats and TruncatedSVD graph embeddings for canonical genes.

    Genes absent from high-confidence STRING interactions receive degree 0 and zero embeddings,
    directly exposing literature/annotation bias on Tdark genes.
    """
    info = pd.read_csv(info_gz, sep="\t", usecols=["#string_protein_id", "preferred_name"])
    string_to_hgnc: dict[str, str] = {}
    for row in info.itertuples(index=False):
        sid = str(row[0])
        sym = str(row[1])
        hid, _ = mapper.resolve(symbol=sym)
        if hid is not None:
            string_to_hgnc[sid] = hid

    hgnc_to_idx = {hid: i for i, hid in enumerate(canonical_hgnc_ids)}
    n_genes = len(canonical_hgnc_ids)

    links = pd.read_csv(links_gz, sep=" ", usecols=["protein1", "protein2", "combined_score"])
    links = links[links["combined_score"] >= min_score]

    p1 = links["protein1"].map(string_to_hgnc).map(hgnc_to_idx)
    p2 = links["protein2"].map(string_to_hgnc).map(hgnc_to_idx)
    valid = p1.notna() & p2.notna() & (p1 != p2)

    rows_idx = p1[valid].to_numpy(dtype=np.int32)
    cols_idx = p2[valid].to_numpy(dtype=np.int32)
    weights = (links.loc[valid, "combined_score"].to_numpy(dtype=np.float32)) / 1000.0

    adj = csr_matrix((weights, (rows_idx, cols_idx)), shape=(n_genes, n_genes), dtype=np.float32)
    # Symmetrize and deduplicate
    adj = cast(csr_matrix, adj.maximum(adj.T))

    degree = np.diff(adj.indptr).astype(int)
    weighted_degree = np.asarray(adj.sum(axis=1)).ravel().astype(np.float32)

    # Symmetric normalization D^{-1/2} A D^{-1/2} before spectral SVD
    inv_sqrt_deg = np.zeros_like(weighted_degree, dtype=np.float32)
    pos = weighted_degree > 0
    inv_sqrt_deg[pos] = 1.0 / np.sqrt(weighted_degree[pos])
    norm_adj = adj.multiply(inv_sqrt_deg[:, None]).multiply(inv_sqrt_deg[None, :]).tocsr()

    n_comp = min(svd_dim, max(1, n_genes - 2))
    svd = TruncatedSVD(n_components=n_comp, random_state=seed)
    emb = svd.fit_transform(norm_adj).astype(np.float32)

    degree_df = pd.DataFrame(
        {
            "hgnc_id": canonical_hgnc_ids,
            "string_degree": degree,
            "string_log1p_degree": np.log1p(degree).astype(np.float32),
            "string_weighted_degree": weighted_degree,
        }
    )
    svd_cols = {f"string_svd_{i}": emb[:, i] for i in range(n_comp)}
    svd_df = pd.DataFrame({"hgnc_id": canonical_hgnc_ids, **svd_cols})
    return degree_df, svd_df
