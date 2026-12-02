"""DepMap expression summaries and annotation-free paralog-buffering features."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from darkdep.data.depmap import parse_depmap_gene_column
from darkdep.data.mapping import CanonicalGeneMapper


def load_depmap_expression_by_hgnc(
    expr_csv: Path | str,
    mapper: CanonicalGeneMapper,
) -> pd.DataFrame:
    """Load DepMap log2(TPM+1) expression and map columns 1:1 to canonical HGNC IDs."""
    raw = pd.read_csv(expr_csv, index_col=0)
    col_to_hgnc: dict[str, str] = {}
    seen_hgnc: set[str] = set()

    for col in raw.columns:
        sym, entrez = parse_depmap_gene_column(str(col))
        hid, _ = mapper.resolve(symbol=sym, entrez_id=entrez)
        if hid is not None and hid not in seen_hgnc:
            col_to_hgnc[col] = hid
            seen_hgnc.add(hid)

    expr = raw[list(col_to_hgnc.keys())].rename(columns=col_to_hgnc)
    return expr.astype(np.float32)


def summarize_gene_expression(
    expr_df: pd.DataFrame,
    *,
    expressed_threshold: float = 1.0,
) -> pd.DataFrame:
    """Compute pan-cancer expression distribution statistics per HGNC gene."""
    vals = expr_df.to_numpy(dtype=np.float32)
    return pd.DataFrame(
        {
            "hgnc_id": expr_df.columns.astype(str),
            "expr_mean": np.nanmean(vals, axis=0),
            "expr_std": np.nanstd(vals, axis=0),
            "expr_q10": np.nanpercentile(vals, 10, axis=0),
            "expr_q50": np.nanpercentile(vals, 50, axis=0),
            "expr_q90": np.nanpercentile(vals, 90, axis=0),
            "expr_frac_expressed": np.nanmean(vals >= expressed_threshold, axis=0),
        }
    )


def compute_lineage_mean_expression(
    expr_df: pd.DataFrame,
    model_df: pd.DataFrame,
    *,
    min_lineage_lines: int = 10,
) -> pd.DataFrame:
    """Compute mean expression per OncotreeLineage for lineages with >= min_lineage_lines."""
    lineages = model_df.set_index("ModelID")["OncotreeLineage"].reindex(expr_df.index)
    counts = lineages.value_counts()
    keep = counts[counts >= min_lineage_lines].index
    mask = lineages.isin(keep)
    return expr_df.loc[mask].groupby(lineages.loc[mask]).mean()


def compute_paralog_buffering_features(
    expr_df: pd.DataFrame,
    paralog_pairs: pd.DataFrame,
    *,
    prefix: str,
    sim_col: str,
    expressed_threshold: float = 1.0,
) -> pd.DataFrame:
    """Compute paralog-buffering expression features for each gene's closest non-self paralog.

    Expects paralog_pairs with columns: ['gene_id', 'paralog_gene_id', sim_col] sorted so the
    top hit per gene_id comes first.
    """
    top1 = paralog_pairs[
        paralog_pairs["gene_id"] != paralog_pairs["paralog_gene_id"]
    ].drop_duplicates(subset=["gene_id"], keep="first")
    top1_map: dict[object, tuple[str, float]] = {
        g: (str(p), float(s))
        for g, p, s in zip(
            top1["gene_id"].tolist(),
            top1["paralog_gene_id"].tolist(),
            top1[sim_col].astype(float).tolist(),
            strict=True,
        )
    }

    expr_cols = set(expr_df.columns)
    rows: list[dict[str, object]] = []
    for gid in expr_df.columns:
        hit = top1_map.get(gid)
        if hit is None:
            rows.append(
                {
                    "hgnc_id": gid,
                    f"{prefix}_has_paralog": 0,
                    f"{prefix}_paralog_sim": 0.0,
                    f"{prefix}_paralog_expr_mean": np.nan,
                    f"{prefix}_paralog_expr_q10": np.nan,
                    f"{prefix}_buffering_vuln_frac": 0.0,
                    f"{prefix}_expr_paralog_corr": np.nan,
                }
            )
            continue

        pid, sim = hit
        if pid not in expr_cols:
            rows.append(
                {
                    "hgnc_id": gid,
                    f"{prefix}_has_paralog": 1,
                    f"{prefix}_paralog_sim": sim,
                    f"{prefix}_paralog_expr_mean": np.nan,
                    f"{prefix}_paralog_expr_q10": np.nan,
                    f"{prefix}_buffering_vuln_frac": 0.0,
                    f"{prefix}_expr_paralog_corr": np.nan,
                }
            )
            continue

        g_vec = expr_df[gid].to_numpy(dtype=np.float32)
        p_vec = expr_df[pid].to_numpy(dtype=np.float32)
        valid = (~np.isnan(g_vec)) & (~np.isnan(p_vec))
        g_v, p_v = g_vec[valid], p_vec[valid]

        # Fraction of cell lines where target gene is expressed but its compensating paralog is low
        vuln_frac = (
            float(np.mean((g_v >= expressed_threshold) & (p_v < expressed_threshold)))
            if len(g_v) > 0
            else 0.0
        )

        corr = (
            float(np.corrcoef(g_v, p_v)[0, 1])
            if len(g_v) > 2 and np.std(g_v) > 0 and np.std(p_v) > 0
            else np.nan
        )
        rows.append(
            {
                "hgnc_id": gid,
                f"{prefix}_has_paralog": 1,
                f"{prefix}_paralog_sim": sim,
                f"{prefix}_paralog_expr_mean": float(np.mean(p_v)) if len(p_v) > 0 else np.nan,
                f"{prefix}_paralog_expr_q10": (
                    float(np.percentile(p_v, 10)) if len(p_v) > 0 else np.nan
                ),
                f"{prefix}_buffering_vuln_frac": vuln_frac,
                f"{prefix}_expr_paralog_corr": corr,
            }
        )
    return pd.DataFrame(rows)
