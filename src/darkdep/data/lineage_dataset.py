"""Build the (gene x tumor_lineage) dataset with lineage-specific paralog-buffering features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from darkdep.config import DepMapQCConfig
from darkdep.data.depmap import parse_depmap_gene_column
from darkdep.data.mapping import CanonicalGeneMapper

LINEAGE_CTX_COLS = [
    "gene_lin_expr",
    "gene_lin_expr_delta",
    "paralog1_sim",
    "paralog1_lin_expr",
    "paralog1_lin_expr_delta",
    "gene_minus_paralog_lin_expr",
]

def build_lineage_panel(
        dep_df: pd.DataFrame,
        eff_df: pd.DataFrame,
        model_df: pd.DataFrame,
        lineage_expr_df: pd.DataFrame,
        esm_paralogs_df: pd.DataFrame,
        canonical_genes_df: pd.DataFrame,
        mapper: CanonicalGeneMapper,
        qc: DepMapQCConfig,
        *,
        dep_frac_threshold: float = 0.25,
) -> pd.DataFrame:
    """Construct a long-format (hgnc_id, lineage) table for lineage-specific modeling."""
    common_lines = dep_df.index.intersection(eff_df.index)
    dep_df = dep_df.loc[common_lines]
    eff_df = eff_df.loc[common_lines]

    lineages = model_df.set_index("ModelID")["OncotreeLineage"].reindex(common_lines)
    lin_counts = lineages.value_counts()
    major_lineages = sorted(
        lin_counts[lin_counts >= qc.min_lineage_cell_lines]
        .index.intersection(lineage_expr_df.index)
        .tolist()
    )

    qc_genes = set(
        canonical_genes_df.loc[
            canonical_genes_df["passes_coverage_qc"].fillna(False), "hgnc_id"
        ].astype(str)
    )
    col_to_hgnc: dict[str, str] = {}
    seen: set[str] = set()
    for col in dep_df.columns:
        sym, entrez = parse_depmap_gene_column(str(col))
        hid, _ = mapper.resolve(symbol=sym, entrez_id=entrez)
        if hid is not None and hid in qc_genes and hid not in seen \
        and hid in lineage_expr_df.columns:
            col_to_hgnc[col] = hid
            seen.add(hid)

    dep_h = dep_df[list(col_to_hgnc.keys())].rename(columns=col_to_hgnc)
    eff_h = eff_df[list(col_to_hgnc.keys())].rename(columns=col_to_hgnc)
    hgnc_list = list(dep_h.columns)

    top1 = (
        esm_paralogs_df[esm_paralogs_df["gene_id"] != esm_paralogs_df["paralog_gene_id"]]
        .drop_duplicates(subset=["gene_id"], keep="first")
        .set_index("gene_id")
    )

    lin_expr_sub = lineage_expr_df.loc[major_lineages]
    pan_expr_mean = lin_expr_sub.mean(axis=0)
    pan_chronos_mean = eff_h.mean(axis=0)

    paralog_ids = [
        str(top1.loc[g, "paralog_gene_id"]) if g in top1.index else None for g in hgnc_list
    ]
    paralog_sims = np.array(
        [float(top1.loc[g, "cosine_similarity"]) if g in top1.index else 0.0 for g in hgnc_list],
        dtype=np.float32,
    )

    frames: list[pd.DataFrame] = []
    lin_arr = lineages.to_numpy()

    for lin in major_lineages:
        mask = lin_arr == lin
        sub_dep = dep_h.loc[mask].to_numpy(dtype=np.float32)
        sub_eff = eff_h.loc[mask].to_numpy(dtype=np.float32)

        valid_n = np.sum(~np.isnan(sub_dep), axis=0)
        dep_frac = np.divide(
            np.sum(sub_dep >= qc.dependency_prob_threshold, axis=0),
            valid_n,
            out=np.zeros(len(hgnc_list), dtype=np.float32),
            where=valid_n > 0,
        )
        mean_eff = np.nanmean(sub_eff, axis=0).astype(np.float32)
        delta_eff = (mean_eff - pan_chronos_mean.to_numpy(dtype=np.float32)).astype(np.float32)

        g_expr = lin_expr_sub.loc[lin, hgnc_list].to_numpy(dtype=np.float32)
        g_expr_delta = (g_expr - pan_expr_mean.loc[hgnc_list].to_numpy(dtype=np.float32)).astype(
            np.float32
        )

        p_expr = np.full(len(hgnc_list), np.nan, dtype=np.float32)
        p_expr_delta = np.full(len(hgnc_list), np.nan, dtype=np.float32)
        expr_cols = set(lin_expr_sub.columns)

        for i, pid in enumerate(paralog_ids):
            if pid is not None and pid in expr_cols:
                val = float(lin_expr_sub.loc[lin, pid])
                p_expr[i] = val
                p_expr_delta[i] = val - float(pan_expr_mean[pid])

        gap = np.where(np.isfinite(p_expr), g_expr - p_expr, 0.0).astype(np.float32)

        frames.append(
            pd.DataFrame(
                {
                    "hgnc_id": hgnc_list,
                    "lineage": lin,
                    "n_valid_in_lineage": valid_n.astype(int),
                    "lineage_dep_frac": dep_frac,
                    "lineage_is_dependent": (dep_frac >= dep_frac_threshold).astype(int),
                    "lineage_mean_chronos": mean_eff,
                    "lineage_delta_chronos": delta_eff,
                    "gene_lin_expr": g_expr,
                    "gene_lin_expr_delta": g_expr_delta,
                    "paralog1_sim": paralog_sims,
                    "paralog1_lin_expr": p_expr,
                    "paralog1_lin_expr_delta": p_expr_delta,
                    "gene_minus_paralog_lin_expr": gap,
                }
            )
        )
    
    panel = pd.concat(frames, ignore_index=True)
    meta_cols = ["hgnc_id", "symbol", "tdl", "dependency_class"]
    return panel.merge(canonical_genes_df[meta_cols], on="hgnc_id", how="left")