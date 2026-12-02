"""DepMap CRISPR dependency loading, library-coverage QC, and selectivity labeling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from darkdep.config import DepMapQCConfig
from darkdep.data.mapping import CanonicalGeneMapper


def parse_depmap_gene_column(col: str) -> tuple[str, str | None]:
    """Parse DepMap column header 'SYMBOL (ENTREZ)' => (symbol, entrex_id)."""
    col = col.strip()
    if " (" in col and col.endswith(")"):
        sym, rest = col.rsplit(" (", 1)
        entrez = rest[:-1].strip()
        return sym.strip(), entrez or None
    return col, None


def summarize_depmap_genes(
    dep_df: pd.DataFrame,
    eff_df: pd.DataFrame,
    model_df: pd.DataFrame,
    common_essential_symbols: set[str],
    qc: DepMapQCConfig,
    mapper: CanonicalGeneMapper | None = None,
) -> pd.DataFrame:
    """Compute per-gene dependency, library coverage QC, and lineage-enrichment statistics."""
    if list(dep_df.columns) != list(eff_df.columns):
        common_cols = [c for c in dep_df.columns if c in eff_df.columns]
        dep_df = dep_df[common_cols]
        eff_df = eff_df[common_cols]

    common_lines = dep_df.index.intersection(eff_df.index)
    dep_df = dep_df.loc[common_lines]
    eff_df = eff_df.loc[common_lines]

    parsed = [parse_depmap_gene_column(c) for c in dep_df.columns]
    symbols = [s for s, _ in parsed]
    entrez_ids = [e for _, e in parsed]

    dep_vals = dep_df.to_numpy(dtype=np.float32)
    eff_vals = eff_df.to_numpy(dtype=np.float32)

    n_valid = np.sum(~np.isnan(dep_vals), axis=0)
    n_dep = np.sum(dep_vals >= qc.dependency_prob_threshold, axis=0)
    frac_dep = np.divide(
        n_dep,
        n_valid,
        out=np.zeros(len(symbols), dtype=np.float64),
        where=n_valid > 0,
    )
    mean_eff = np.nanmean(eff_vals, axis=0)
    std_eff = np.nanstd(eff_vals, axis=0)

    # Lineage enrichment across lineages meeting min_lineage_cell_lines
    lineages = model_df.set_index("ModelID")["OncotreeLineage"].reindex(common_lines)
    lin_counts = lineages.value_counts()
    major_lineages = lin_counts[lin_counts >= qc.min_lineage_cell_lines].index.tolist()
    lin_arr = lineages.to_numpy()

    best_lineage = np.array([""] * len(symbols), dtype=object)
    best_lin_frac = np.zeros(len(symbols), dtype=np.float64)
    best_bg_frac = np.zeros(len(symbols), dtype=np.float64)
    best_enrichment = np.full(len(symbols), -np.inf, dtype=np.float64)
    best_delta_eff = np.zeros(len(symbols), dtype=np.float64)

    for lin in major_lineages:
        mask = lin_arr == lin
        sub_dep = dep_vals[mask, :]
        bg_dep = dep_vals[~mask, :]
        sub_eff = eff_vals[mask, :]
        bg_eff = eff_vals[~mask, :]

        sub_n = np.sum(~np.isnan(sub_dep), axis=0)
        bg_n = np.sum(~np.isnan(bg_dep), axis=0)
        valid_both = (sub_n >= qc.min_lineage_cell_lines) & (bg_n >= qc.min_lineage_cell_lines)

        sub_f = np.divide(
            np.sum(sub_dep >= qc.dependency_prob_threshold, axis=0),
            sub_n,
            out=np.zeros(len(symbols), dtype=np.float64),
            where=sub_n > 0,
        )
        bg_f = np.divide(
            np.sum(bg_dep >= qc.dependency_prob_threshold, axis=0),
            bg_n,
            out=np.zeros(len(symbols), dtype=np.float64),
            where=bg_n > 0,
        )
        enrich = np.where(valid_both, sub_f - bg_f, -np.inf)

        sub_mean = np.zeros(len(symbols), dtype=np.float64)
        bg_mean = np.zeros(len(symbols), dtype=np.float64)
        if np.any(valid_both):
            sub_mean[valid_both] = np.nanmean(sub_eff[:, valid_both], axis=0)
            bg_mean[valid_both] = np.nanmean(bg_eff[:, valid_both], axis=0)
        delta_eff = sub_mean - bg_mean

        improved = enrich > best_enrichment
        best_enrichment = np.where(improved, enrich, best_enrichment)
        best_lin_frac = np.where(improved, sub_f, best_lin_frac)
        best_bg_frac = np.where(improved, bg_f, best_bg_frac)
        best_lineage = np.where(improved, lin, best_lineage)
        best_delta_eff = np.where(improved, delta_eff, best_delta_eff)

    best_enrichment = np.where(np.isfinite(best_enrichment), best_enrichment, 0.0)

    out = pd.DataFrame(
        {
            "depmap_symbol": symbols,
            "depmap_entrez_id": entrez_ids,
            "is_common_essential": [s in common_essential_symbols for s in symbols],
            "n_valid_lines": n_valid.astype(int),
            "passes_coverage_qc": n_valid >= qc.min_valid_cell_lines,
            "n_dep": n_dep.astype(int),
            "frac_dep": frac_dep,
            "mean_chronos": mean_eff,
            "std_chronos": std_eff,
            "best_lineage": best_lineage,
            "best_lineage_dep_frac": best_lin_frac,
            "background_dep_frac": best_bg_frac,
            "lineage_dep_enrichment": best_enrichment,
            "lineage_delta_chronos": best_delta_eff,
        }
    )

    def _label(row: pd.Series) -> str:
        if row["is_common_essential"] or row["frac_dep"] >= qc.pan_essential_fraction:
            return "pan_essential"
        if row["n_dep"] >= qc.selective_min_cell_lines:
            return "selective"
        if row["n_dep"] >= 1:
            return "rare"
        return "non_essential"

    out["dependency_class"] = out.apply(_label, axis=1)
    out["is_lineage_enriched"] = (
        out["passes_coverage_qc"]
        & (out["dependency_class"] == "selective")
        & (out["best_lineage_dep_frac"] >= qc.lineage_enriched_min_frac)
        & (out["lineage_dep_enrichment"] >= qc.lineage_enriched_min_delta_frac)
        & (out["lineage_delta_chronos"] <= qc.lineage_enriched_max_delta_eff)
    )

    if mapper is not None:
        resolved = [
            mapper.resolve(symbol=s, entrez_id=e)
            for s, e in zip(out["depmap_symbol"], out["depmap_entrez_id"], strict=False)
        ]
        out["hgnc_id"] = [r[0] for r in resolved]
        out["depmap_match_method"] = [r[1] for r in resolved]

    return out


def load_common_essential_symbols(path: Path | str) -> set[str]:
    """Load DepMap inferred common essential gene symbols."""
    df = pd.read_csv(path)
    return {parse_depmap_gene_column(x)[0] for x in df.iloc[:, 0].dropna()}
