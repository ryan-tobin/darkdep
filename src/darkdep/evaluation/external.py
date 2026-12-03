"""Orthogonal external validation (gnomAD v4.1 LOEUF, DEMETER2 RNAi, Sanger Project Score)
and prioritization of unscreened Tdark genes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

from darkdep.data.depmap import parse_depmap_gene_column
from darkdep.data.mapping import CanonicalGeneMapper
from darkdep.evaluation.metrics import compute_binary_metrics
from darkdep.models.tabular import (
    ESM_PARALOG_COLS,
    EXPR_COLS,
    _make_esm_context_hgb,
    _make_esm_linear,
)


def load_gnomad_constraint(path: Path | str, mapper: CanonicalGeneMapper) -> pd.DataFrame:
    """Load gnomAD v4.1 MANE/canonical LOEUF and pLI constraint metrics per HGNC gene."""
    cols = ["gene", "canonical", "mane_select", "lof.pLI", "lof.oe_ci.upper"]
    df = pd.read_csv(path, sep="\t", usecols=cols, low_memory=False)
    df["is_mane"] = df["mane_select"].astype(str).str.lower() == "true"
    df["is_canon"] = df["canonical"].astype(str).str.lower() == "true"
    df = df[df["is_mane"] | df["is_canon"]].copy()

    df["loeuf"] = pd.to_numeric(df["lof.oe_ci.upper"], errors="coerce")
    df["pli"] = pd.to_numeric(df["lof.pLI"], errors="coerce")
    df = df.dropna(subset=["loeuf"])

    # Prefer MANE Select over canonical, then lowest LOEUF
    df = df.sort_values(["is_mane", "is_canon", "loeuf"], ascending=[False, False, True])
    resolved = [mapper.resolve(symbol=str(g))[0] for g in df["gene"]]
    df["hgnc_id"] = resolved
    df = (
        df.dropna(subset=["hgnc_id"])
        .drop_duplicates(subset=["hgnc_id"], keep="first")
        .reset_index(drop=True)
    )
    return df[["hgnc_id", "loeuf", "pli"]]


def summarize_external_screen(
    csv_path: Path | str,
    mapper: CanonicalGeneMapper,
    *,
    genes_in_rows: bool,
    essential_cutoff: float = -0.5,
    min_dep_lines: int = 10,
) -> pd.DataFrame:
    """Summarize an external gene-effect matrix (DEMETER2 RNAi or Sanger Project Score)."""
    raw = pd.read_csv(csv_path, index_col=0)
    if genes_in_rows:
        # DEMETER2 has genes in rows ("SYMBOL (ENTREZ)") and cell lines in columns
        mat = raw.to_numpy(dtype=np.float32)
        labels = [str(x) for x in raw.index]
        axis = 1
    else:
        # Sanger Project Score has cell lines in rows and genes in columns
        mat = raw.to_numpy(dtype=np.float32)
        labels = [str(x) for x in raw.columns]
        axis = 0

    n_valid = np.sum(~np.isnan(mat), axis=axis)
    n_dep = np.sum(mat <= essential_cutoff, axis=axis)
    mean_eff = np.nanmean(mat, axis=axis)

    parsed = [parse_depmap_gene_column(lbl) for lbl in labels]
    hgnc_ids = [mapper.resolve(symbol=s, entrez_id=e)[0] for s, e in parsed]

    out = pd.DataFrame(
        {
            "hgnc_id": hgnc_ids,
            "ext_n_valid": n_valid.astype(int),
            "ext_n_dep": n_dep.astype(int),
            "ext_mean_eff": mean_eff.astype(np.float32),
            "ext_is_essential": (n_dep >= min_dep_lines).astype(int),
        }
    )
    return (
        out.dropna(subset=["hgnc_id"])
        .sort_values("ext_n_valid", ascending=False)
        .drop_duplicates(subset=["hgnc_id"], keep="first")
        .reset_index(drop=True)
    )


def evaluate_oof_on_external(
    oof_df: pd.DataFrame,
    ext_df: pd.DataFrame,
    *,
    source_name: str,
    score_cols: list[str],
) -> pd.DataFrame:
    """Evaluate out-of-fold DepMap predictions against an independent external screen by TDL."""
    merged = oof_df.merge(ext_df, on="hgnc_id", how="inner")
    merged = merged[merged["ext_n_valid"] >= 50].copy()

    rows: list[dict[str, object]] = []
    for tdl in ["Tclin", "Tchem", "Tbio", "Tdark"]:
        sub = merged[merged["tdl"] == tdl]
        y_bin = sub["ext_is_essential"].to_numpy(dtype=int)
        y_eff = sub["ext_mean_eff"].to_numpy(dtype=float)
        for col in score_cols:
            s = sub[col].to_numpy(dtype=float)
            m = compute_binary_metrics(y_bin, s)
            # Negative Chronos/DEMETER2 = more essential, so flip sign for positive correlation
            rho = float(spearmanr(-y_eff, s).statistic) if len(sub) >= 10 else float("nan")
            rows.append(
                {
                    "external_source": source_name,
                    "model": col.removeprefix("score_"),
                    "tdl": tdl,
                    "n_genes": len(sub),
                    "n_pos": int(y_bin.sum()),
                    "auroc": m["auroc"],
                    "auprc": m["auprc"],
                    "spearman_rho": rho,
                }
            )
    return pd.DataFrame(rows)


def score_unscreened_tdark_genes(
    feat_df: pd.DataFrame,
    esm_hgnc_ids: list[str],
    esm_mean: np.ndarray,
    esm_max: np.ndarray,
    gnomad_df: pd.DataFrame,
    esm_paralogs_df: pd.DataFrame,
    canonical_genes_df: pd.DataFrame,
    *,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Train final annotation-free models on all QC-passing screened DepMap genes and score
    all unscreened Tdark genes, cross-referencing gnomAD v4.1 LOEUF constraint.
    """
    esm_pos = {gid: i for i, gid in enumerate(esm_hgnc_ids)}
    df = feat_df[feat_df["hgnc_id"].isin(esm_pos)].copy().reset_index(drop=True)

    train_df = df[df["passes_coverage_qc"].fillna(False)].reset_index(drop=True)
    y_train = train_df["dependency_class"].isin(["pan_essential", "selective"]).astype(int).to_numpy()

    unscreened_tdark = df[
        (df["dependency_class"] == "unscreened") & (df["tdl"] == "Tdark")
    ].reset_index(drop=True)

    tr_idx = [esm_pos[g] for g in train_df["hgnc_id"]]
    un_idx = [esm_pos[g] for g in unscreened_tdark["hgnc_id"]]

    x_esm_tr = np.hstack([esm_mean[tr_idx], esm_max[tr_idx]]).astype(np.float32)
    x_esm_un = np.hstack([esm_mean[un_idx], esm_max[un_idx]]).astype(np.float32)

    x_tab_tr = train_df[EXPR_COLS + ESM_PARALOG_COLS].to_numpy(dtype=np.float32)
    x_tab_un = unscreened_tdark[EXPR_COLS + ESM_PARALOG_COLS].to_numpy(dtype=np.float32)

    # 1. Pure protein model (works even for unscreened genes without CCLE expression)
    m_seq = _make_esm_linear(seed)
    m_seq.fit(x_esm_tr, y_train)
    unscreened_tdark["pred_prob_esm2_only"] = m_seq.predict_proba(x_esm_un)[:, 1]

    # 2. Full annotation-free protein + expression + paralog-buffering model
    m_full = _make_esm_context_hgb(x_esm_tr.shape[1], x_tab_tr.shape[1], seed)
    m_full.fit(np.hstack([x_esm_tr, x_tab_tr]).astype(np.float32), y_train)
    unscreened_tdark["pred_prob_esm2_expr_paralog"] = m_full.predict_proba(
        np.hstack([x_esm_un, x_tab_un]).astype(np.float32)
    )[:, 1]
    unscreened_tdark["has_ccle_expression"] = unscreened_tdark["expr_mean"].notna()

    # Attach top ESM-2 paralog symbol and gnomAD v4.1 LOEUF constraint
    hgnc_to_sym = dict(
        zip(canonical_genes_df["hgnc_id"].astype(str), canonical_genes_df["symbol"].astype(str), strict=False)
    )
    top1 = (
        esm_paralogs_df[esm_paralogs_df["gene_id"] != esm_paralogs_df["paralog_gene_id"]]
        .drop_duplicates(subset=["gene_id"], keep="first")
        .rename(columns={"gene_id": "hgnc_id", "cosine_similarity": "top_paralog_cos_sim"})
    )
    top1["top_paralog_symbol"] = top1["paralog_gene_id"].map(hgnc_to_sym)

    out = (
        unscreened_tdark.merge(
            top1[["hgnc_id", "top_paralog_symbol", "top_paralog_cos_sim"]],
            on="hgnc_id",
            how="left",
        )
        .merge(gnomad_df, on="hgnc_id", how="left")
        .sort_values("pred_prob_esm2_expr_paralog", ascending=False)
        .reset_index(drop=True)
    )

    # Orthogonal evolutionary validation: do top-decile predicted unscreened Tdark genes have lower LOEUF?
    with_gnomad = out.dropna(subset=["loeuf"]).copy()
    cut90 = float(with_gnomad["pred_prob_esm2_expr_paralog"].quantile(0.90))
    top_loeuf = with_gnomad.loc[with_gnomad["pred_prob_esm2_expr_paralog"] >= cut90, "loeuf"]
    rest_loeuf = with_gnomad.loc[with_gnomad["pred_prob_esm2_expr_paralog"] < cut90, "loeuf"]
    stat = mannwhitneyu(top_loeuf, rest_loeuf, alternative="less")
    rho_loeuf = float(
        spearmanr(with_gnomad["pred_prob_esm2_expr_paralog"], -with_gnomad["loeuf"]).statistic
    )
    gnomad_summary = {
        "n_unscreened_tdark_total": float(len(out)),
        "n_with_gnomad_loeuf": float(len(with_gnomad)),
        "top_decile_median_loeuf": float(top_loeuf.median()),
        "rest_median_loeuf": float(rest_loeuf.median()),
        "mannwhitney_p_top_more_constrained": float(stat.pvalue),
        "spearman_pred_vs_neg_loeuf": rho_loeuf,
    }
    return out, gnomad_summary