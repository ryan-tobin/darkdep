"""Generate publication-ready multi-panel figures (Figures 1-4) from saved darkdep outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TDL_ORDER = ["Tclin", "Tchem", "Tbio", "Tdark"]

# Colorblind-safe Okabe-Ito palette
PALETTE = {
    "esm2_expr_paralog": "#0072B2",      # deep blue
    "esm2_pca_expr_paralog": "#0072B2",
    "expr_esm2_paralog": "#56B4E9",      # sky blue
    "expr_seq_paralog": "#009E73",       # bluish green
    "expr_only": "#E69F00",              # orange
    "esm2_only": "#CC79A7",              # reddish purple
    "string_ppi": "#D55E00",             # vermilion
    "string_only": "#D55E00",
    "string_expr_paralog": "#009E73",
    "label_shuffle_control": "#7F7F7F",  # neutral gray
}

MODEL_LABELS = {
    "esm2_expr_paralog": "ESM-2 + Expr + Paralog (ours)",
    "esm2_pca_expr_paralog": "ESM-2 PCA + Expr + Paralog (ours)",
    "expr_esm2_paralog": "Expr + ESM-2 Paralog",
    "expr_seq_paralog": "Expr + MMseqs2 Paralog",
    "expr_only": "Expression Only",
    "esm2_only": "ESM-2 Sequence Only",
    "string_ppi": "STRING PPI (Curated)",
    "string_only": "STRING PPI Only (Curated)",
    "string_expr_paralog": "STRING + Expr + Paralog",
    "label_shuffle_control": "Label-Shuffle Control",
}


def _apply_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "legend.fontsize": 8.2,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=300)
    fig.savefig(out_dir / f"{stem}.pdf")
    plt.close(fig)


def make_figure1_streetlight(
    canonical_genes_path: Path,
    phase3_metrics_path: Path,
    rigor_boot_path: Path,
    out_dir: Path,
) -> None:
    """Figure 1: DepMap screening gap, TDL AUROC streetlight cliff, and Tdark bootstrap CIs."""
    _apply_pub_style()
    genes = pd.read_parquet(canonical_genes_path)
    p3 = pd.read_csv(phase3_metrics_path)
    boot = pd.read_csv(rigor_boot_path)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1))

    # Panel A: Unscreened fraction by Pharos TDL
    ax = axes[0]
    g_tdl = genes[genes["tdl"].isin(TDL_ORDER)]
    pct_un = (
        g_tdl.groupby("tdl")["screened_in_depmap"]
        .apply(lambda s: 100.0 * (1.0 - s.mean()))
        .reindex(TDL_ORDER)
    )
    bar_colors = ["#BBBBBB", "#999999", "#777777", "#D55E00"]
    bars = ax.bar(TDL_ORDER, pct_un.values, color=bar_colors, width=0.6)
    for bar, val in zip(bars, pct_un.values, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.6,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    ax.set_ylim(0, max(pct_un.values) * 1.18)
    ax.set_ylabel("Unscreened in DepMap 24Q4 (%)")
    ax.set_title("A. CRISPR Screening Blind Spot")

    # Panel B: Selective-only 30%-homology AUROC across TDL strata
    ax = axes[1]
    sel = p3[p3["task"] == "selective_only"]
    x = np.arange(len(TDL_ORDER))
    order = [
        "esm2_expr_paralog",
        "expr_seq_paralog",
        "expr_only",
        "esm2_only",
        "string_ppi",
        "label_shuffle_control",
    ]
    for m in order:
        sub = sel[sel["model"] == m].set_index("tdl").reindex(TDL_ORDER)
        ls = "--" if m == "label_shuffle_control" else "-"
        lw = 2.4 if m in {"esm2_expr_paralog", "string_ppi"} else 1.6
        ax.plot(
            x,
            sub["auroc"].values,
            marker="o",
            linestyle=ls,
            linewidth=lw,
            color=PALETTE[m],
            label=MODEL_LABELS[m],
        )
        if m in {"esm2_expr_paralog", "string_ppi"}:
            ax.fill_between(
                x,
                sub["auroc_ci_lo"].values,
                sub["auroc_ci_hi"].values,
                color=PALETTE[m],
                alpha=0.14,
            )
    ax.set_xticks(x, TDL_ORDER)
    ax.set_ylim(0.34, 0.93)
    ax.set_ylabel("AUROC (5-Fold 30% Homology Split)")
    ax.set_title("B. Streetlight Cliff & Tdark Rescue")
    ax.legend(
        loc="lower left",
        fontsize=7.0,
        frameon=True,
        facecolor="white",
        framealpha=0.9,
        edgecolor="none",
    )

    # Panel C: Paired bootstrap Delta AUROC on Tdark (Phase 3 gene-level)
    ax = axes[2]
    b3 = boot[boot["scope"] == "phase3_gene_Tdark"].copy()
    labels = [
        f"{r.model_a.removeprefix('score_')}\nvs. {r.model_b.removeprefix('score_')}"
        for r in b3.itertuples(index=False)
    ]
    y_pos = np.arange(len(b3))
    deltas = b3["delta_auroc"].to_numpy()
    err_lo = deltas - b3["delta_auroc_ci_lo"].to_numpy()
    err_hi = b3["delta_auroc_ci_hi"].to_numpy() - deltas
    ax.axvline(0.0, color="#666666", linestyle="--", linewidth=1.0)
    ax.errorbar(
        deltas,
        y_pos,
        xerr=[err_lo, err_hi],
        fmt="o",
        color="#0072B2",
        ecolor="#0072B2",
        capsize=3.5,
        linewidth=1.8,
    )
    for yp, d, pval in zip(y_pos, deltas, b3["p_auroc"].to_numpy(), strict=True):
        ptxt = "p<0.001" if pval < 0.001 else f"p={pval:.3f}"
        ax.text(d, yp - 0.24, f"{d:+.3f} ({ptxt})", ha="center", va="bottom", fontsize=7.6)
    ax.set_yticks(y_pos, labels, fontsize=7.6)
    ax.invert_yaxis()
    ax.set_ylim(len(b3) - 0.35, -0.75)
    ax.set_xlabel("Paired Bootstrap ΔAUROC on Tdark (95% CI)")
    ax.set_title("C. Tdark Paired Significance")

    fig.tight_layout()
    _save_fig(fig, out_dir, "figure1_streetlight_and_rescue")


def make_figure2_rigor_and_scaling(
    leakage_path: Path,
    scaling_path: Path,
    confounder_path: Path,
    out_dir: Path,
) -> None:
    """Figure 2: Homology leakage inflation, ESM-2 650M vs 3B scaling, and confounder controls."""
    _apply_pub_style()
    leak = pd.read_csv(leakage_path)
    scale = pd.read_csv(scaling_path)
    conf = pd.read_csv(confounder_path)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))

    # Panel A: Random vs 30%-homology AUROC inflation on Tdark & Tclin
    ax = axes[0]
    models = ["esm2_only", "esm2_expr_paralog", "string_ppi", "expr_seq_paralog"]
    x = np.arange(len(models))
    w = 0.35
    inf_tdark = (
        leak[leak["tdl"] == "Tdark"].set_index("model").reindex(models)["inflation_delta"].values
    )
    inf_tclin = (
        leak[leak["tdl"] == "Tclin"].set_index("model").reindex(models)["inflation_delta"].values
    )
    ax.axhline(0.0, color="#555555", linewidth=0.9)
    ax.bar(x - w / 2, inf_tclin, width=w, color="#56B4E9", label="Tclin")
    ax.bar(x + w / 2, inf_tdark, width=w, color="#D55E00", label="Tdark")
    ax.set_xticks(x, [m.replace("_", "\n") for m in models], fontsize=8.0)
    ax.set_ylabel("AUROC Inflation (Random − Homology 30%)")
    ax.set_title("A. Homology Leakage (36.6% Shared)")
    ax.legend()

    # Panel B: ESM-2 650M vs 3B scaling across TDLs (selective_only)
    ax = axes[1]
    sc_sel = scale[scale["task"] == "selective_only"]
    x_tdl = np.arange(len(TDL_ORDER))
    for m, col, ls, lbl in [
        ("esm2_650m_expr_paralog", "#0072B2", "-", "650M + Expr + Paralog"),
        ("esm2_3b_expr_paralog", "#56B4E9", "--", "3B + Expr + Paralog"),
        ("esm2_650m_only", "#CC79A7", "-", "650M Seq Only"),
        ("esm2_3b_only", "#999999", "--", "3B Seq Only"),
    ]:
        sub = sc_sel[sc_sel["model"] == m].set_index("tdl").reindex(TDL_ORDER)
        ax.plot(
            x_tdl,
            sub["auroc"].values,
            marker="s",
            linestyle=ls,
            linewidth=1.8,
            color=col,
            label=lbl,
        )
    ax.set_xticks(x_tdl, TDL_ORDER)
    ax.set_ylim(0.55, 0.90)
    ax.set_ylabel("AUROC (30% Homology Split)")
    ax.set_title("B. PLM Scaling Saturation (650M vs 3B)")
    ax.legend(loc="lower left", fontsize=7.6)

    # Panel C: Confounder control on Tdark (n=1,958)
    ax = axes[2]
    cov_base = float(conf["auroc_covariates_only"].iloc[0])
    esm_only_full = float(
        conf.loc[conf["model"] == "score_esm2_only", "auroc_covariates_plus_model"].iloc[0]
    )
    full_model = float(
        conf.loc[conf["model"] == "score_esm2_expr_paralog", "auroc_covariates_plus_model"].iloc[0]
    )
    names = ["log(len) +\nmean expr", "+ ESM-2\nonly", "+ ESM-2 +\nParalog Model"]
    vals = [cov_base, esm_only_full, full_model]
    bars = ax.bar(names, vals, color=["#999999", "#CC79A7", "#0072B2"], width=0.55)
    for bar, v in zip(bars, vals, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + 0.008,
            f"{v:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    ax.set_ylim(0.50, 0.82)
    ax.set_ylabel("5-Fold AUROC on Tdark")
    ax.set_title("C. Confounder Control (Length + Expr)")

    fig.tight_layout()
    _save_fig(fig, out_dir, "figure2_rigor_and_scaling")


def make_figure3_lineage_generalization(
    lineage_metrics_path: Path,
    dcs_path: Path,
    llo_path: Path,
    out_dir: Path,
) -> None:
    """Figure 3: Lineage-specific 5-way ablation, Double Cold-Start, and 24-fold LLO."""
    _apply_pub_style()
    lin = pd.read_csv(lineage_metrics_path)
    dcs = pd.read_csv(dcs_path)
    llo = pd.read_csv(llo_path)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1))

    # Panel A: 5-way lineage ablation across TDLs (selective_only)
    ax = axes[0]
    sub_sel = lin[lin["subset"] == "selective_only"]
    x = np.arange(len(TDL_ORDER))
    for m in [
        "esm2_pca_expr_paralog",
        "expr_esm2_paralog",
        "string_expr_paralog",
        "expr_only",
        "string_only",
    ]:
        s = sub_sel[sub_sel["model"] == m].set_index("tdl").reindex(TDL_ORDER)
        lw = 2.4 if m in {"esm2_pca_expr_paralog", "string_only"} else 1.5
        ax.plot(
            x,
            s["auroc"].values,
            marker="o",
            linewidth=lw,
            color=PALETTE[m],
            label=MODEL_LABELS[m],
        )
    ax.set_xticks(x, TDL_ORDER)
    ax.set_ylim(0.74, 0.96)
    ax.set_ylabel("Lineage-Specific AUROC")
    ax.set_title("A. Gene × Lineage 5-Way Ablation")
    ax.legend(loc="lower left", fontsize=7.2)

    # Panel B: Double Cold-Start (Unseen 30% Cluster x Unseen Lineage)
    ax = axes[1]
    w = 0.35
    d_expr = dcs[dcs["model"] == "expr_only"].set_index("tdl").reindex(TDL_ORDER)["auroc"].values
    d_esm = (
        dcs[dcs["model"] == "esm2_pca_expr_paralog"]
        .set_index("tdl")
        .reindex(TDL_ORDER)["auroc"]
        .values
    )
    ax.bar(x - w / 2, d_expr, width=w, color=PALETTE["expr_only"], label="Expression Only")
    ax.bar(
        x + w / 2,
        d_esm,
        width=w,
        color=PALETTE["esm2_pca_expr_paralog"],
        label="ESM-2 PCA + Paralog",
    )
    for xi, ve in zip(x, d_esm, strict=True):
        ax.text(xi + w / 2, ve + 0.008, f"{ve:.3f}", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(x, TDL_ORDER)
    ax.set_ylim(0.70, 0.98)
    ax.set_ylabel("Double Cold-Start AUROC")
    ax.set_title("B. Unseen Cluster × Unseen Tumor")
    ax.legend(loc="upper right", fontsize=7.6)

    # Panel C: 24-Fold Leave-Lineage-Out on Tdark (boxplot across 24 tumor types)
    ax = axes[2]
    llo_expr = llo[llo["model"] == "expr_only"]["auroc_selective_tdark"].to_numpy()
    llo_esm = llo[llo["model"] == "esm2_pca_expr_paralog"]["auroc_selective_tdark"].to_numpy()
    bp = ax.boxplot(
        [llo_expr, llo_esm],
        tick_labels=["Expr Only\n(24 lineages)", "ESM-2 PCA +\nParalog (24 lineages)"],
        patch_artist=True,
        widths=0.5,
    )
    for patch, color in zip(
        bp["boxes"], [PALETTE["expr_only"], PALETTE["esm2_pca_expr_paralog"]], strict=True
    ):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    ax.set_ylim(0.72, 1.02)
    ax.set_ylabel("Held-Out Tumor Lineage AUROC (Tdark)")
    ax.set_title("C. 24-Fold Leave-Lineage-Out")

    fig.tight_layout()
    _save_fig(fig, out_dir, "figure3_lineage_generalization")


def make_figure4_external_and_unscreened(
    ext_val_path: Path,
    unscreened_path: Path,
    gnomad_val_path: Path,
    out_dir: Path,
) -> None:
    """Figure 4: Sanger Project Score validation, gnomAD LOEUF constraint, & unscreened Tdark hits."""
    _apply_pub_style()
    ext = pd.read_csv(ext_val_path)
    un = pd.read_csv(unscreened_path)
    gstat = pd.read_csv(gnomad_val_path).iloc[0]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1))

    # Panel A: Sanger Project Score AUROC across TDLs
    ax = axes[0]
    sanger = ext[ext["external_source"] == "Sanger_ProjectScore"]
    x = np.arange(len(TDL_ORDER))
    for m in ["esm2_expr_paralog", "expr_seq_paralog", "expr_only", "esm2_only", "string_ppi"]:
        s = sanger[sanger["model"] == m].set_index("tdl").reindex(TDL_ORDER)
        lw = 2.4 if m in {"esm2_expr_paralog", "string_ppi"} else 1.5
        ax.plot(
            x,
            s["auroc"].values,
            marker="o",
            linewidth=lw,
            color=PALETTE[m],
            label=MODEL_LABELS[m],
        )
    ax.set_xticks(x, TDL_ORDER)
    ax.set_ylim(0.62, 0.92)
    ax.set_ylabel("External AUROC (Sanger KY Library)")
    ax.set_title("A. Cross-Consortium Validation")
    ax.legend(loc="lower left", fontsize=7.2)

    # Panel B: gnomAD v4.1 LOEUF constraint on unscreened Tdark genes
    ax = axes[1]
    wg = un.dropna(subset=["loeuf"]).copy()
    cut90 = float(wg["pred_prob_esm2_expr_paralog"].quantile(0.90))
    top_l = wg.loc[wg["pred_prob_esm2_expr_paralog"] >= cut90, "loeuf"].to_numpy()
    rest_l = wg.loc[wg["pred_prob_esm2_expr_paralog"] < cut90, "loeuf"].to_numpy()
    bp = ax.boxplot(
        [top_l, rest_l],
        tick_labels=[f"Top 10%\n(n={len(top_l)})", f"Bottom 90%\n(n={len(rest_l)})"],
        patch_artist=True,
        widths=0.5,
        showfliers=False,
    )
    for patch, color in zip(bp["boxes"], ["#0072B2", "#CCCCCC"], strict=True):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)
    pval = float(gstat["mannwhitney_p_top_more_constrained"])
    ax.set_ylabel("gnomAD v4.1 LOEUF (Lower = More Essential)")
    ax.set_title(f"B. Unscreened Tdark Constraint\n(Mann–Whitney p={pval:.2e})")

    # Panel C: Unscreened Tdark candidate landscape (predicted prob vs CCLE expression)
    ax = axes[2]
    has_expr = un.dropna(subset=["expr_mean"]).copy()
    hi_expr = has_expr[has_expr["expr_mean"] >= 1.0]
    lo_expr = has_expr[has_expr["expr_mean"] < 1.0]
    ax.scatter(
        lo_expr["expr_mean"],
        lo_expr["pred_prob_esm2_expr_paralog"],
        s=14,
        alpha=0.35,
        color="#BBBBBB",
        label="Low expr (<1 log2 TPM)",
    )
    ax.scatter(
        hi_expr["expr_mean"],
        hi_expr["pred_prob_esm2_expr_paralog"],
        s=20,
        alpha=0.75,
        color="#0072B2",
        label="Expressed (>=1 log2 TPM)",
    )
    top_expressed = hi_expr.sort_values("pred_prob_esm2_expr_paralog", ascending=False).head(6)
    offsets = {
        "C11orf98": (5, 2),
        "MT-ATP8": (-52, -12),
        "EIF3CL": (-44, 4),
        "CCZ1B": (6, -2),
        "SMIM26": (6, -9),
        "RGPD5": (6, 2),
    }
    for r in top_expressed.itertuples(index=False):
        sym = str(r.symbol)
        dx, dy = offsets.get(sym, (5, 3))
        ax.annotate(
            sym,
            (float(r.expr_mean), float(r.pred_prob_esm2_expr_paralog)),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=7.6,
            fontweight="bold",
        )
    ax.set_xlim(-0.5, 17.8)
    ax.set_ylim(0.02, 1.02)
    ax.set_xlabel("Mean Cancer Expression (log2 TPM+1)")
    ax.set_ylabel("Predicted Essentiality Probability")
    ax.set_title("C. Unscreened Tdark Triage")
    ax.legend(loc="lower right", fontsize=7.4)

    fig.tight_layout()
    _save_fig(fig, out_dir, "figure4_external_and_unscreened")