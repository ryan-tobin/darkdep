"""Clean 5-way ablation for 5-fold 30%-homology lineage-specific dependency prediction on Modal L4."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

import modal

app = modal.App("darkdep-lineage-train")
vol = modal.Volume.from_name("darkdep-embeddings", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.3",
        "safetensors>=0.4",
        "numpy>=1.26",
        "pandas>=2.2",
        "pyarrow>=16.0",
        "scikit-learn>=1.5",
        "scipy>=1.13",
        "pyyaml>=6.0",
        "pydantic>=2.7",
    )
    .add_local_python_source("darkdep")
)


def _within_gene_lineage_spearman(
    df: pd.DataFrame,
    pred_col: str,
    target_col: str = "lineage_mean_chronos",
) -> pd.DataFrame:
    """Compute per-gene Spearman rho across the 24 tumor lineages, summarized by Pharos TDL."""
    import numpy as np
    import pandas as pd
    from scipy.stats import spearmanr

    rows: list[dict[str, object]] = []
    for (gid, tdl), grp in df.groupby(["hgnc_id", "tdl"], observed=True):
        y = grp[target_col].to_numpy(dtype=float)
        p = grp[pred_col].to_numpy(dtype=float)
        if len(y) >= 10 and np.std(y) > 1e-6 and np.std(p) > 1e-6:
            rho = float(spearmanr(y, p).statistic)
            if np.isfinite(rho):
                rows.append({"hgnc_id": gid, "tdl": tdl, "gene_lineage_rho": rho})
    per_gene = pd.DataFrame(rows)
    return (
        per_gene.groupby("tdl")["gene_lineage_rho"]
        .agg(n_genes="count", median_rho="median", mean_rho="mean")
        .reindex(["Tclin", "Tchem", "Tbio", "Tdark"])
    )


@app.function(gpu="L4", image=image, volumes={"/vol": vol}, timeout=3600)
def train_lineage_cv(epochs: int = 12, batch_size: int = 2048, pca_dim: int = 64) -> str:
    import numpy as np
    import pandas as pd
    from safetensors.numpy import load_file
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    from darkdep.data.lineage_dataset import LINEAGE_CTX_COLS
    from darkdep.evaluation.metrics import compute_regression_metrics, stratified_tdl_evaluation
    from darkdep.models.dual_encoder import train_and_predict_fold
    from darkdep.splits.homology import load_mmseqs_clusters, make_homology_folds

    panel = pd.read_parquet("/vol/processed/lineage_panel.parquet")
    clusters = load_mmseqs_clusters("/vol/processed/mmseqs_30_cluster.tsv")
    string_svd = pd.read_parquet("/vol/processed/string_svd.parquet")
    esm_idx = pd.read_parquet("/vol/esm2_650m_index.parquet")
    tensors = load_file("/vol/esm2_650m.safetensors")

    esm_pos = {gid: i for i, gid in enumerate(esm_idx["hgnc_id"].astype(str))}
    panel = (
        panel.merge(clusters.rename(columns={"gene_id": "hgnc_id"}), on="hgnc_id", how="inner")
        .merge(string_svd, on="hgnc_id", how="inner")
    )
    panel = panel[panel["hgnc_id"].isin(esm_pos)].reset_index(drop=True)

    lin_ohe = pd.get_dummies(panel["lineage"], prefix="lin", dtype=np.float32).to_numpy()
    x_expr_only = np.hstack(
        [panel[["gene_lin_expr", "gene_lin_expr_delta"]].to_numpy(dtype=np.float32), lin_ohe]
    )
    x_expr_paralog = np.hstack([panel[LINEAGE_CTX_COLS].to_numpy(dtype=np.float32), lin_ohe])

    svd_cols = [c for c in panel.columns if c.startswith("string_svd_")]
    x_string = panel[svd_cols].to_numpy(dtype=np.float32)

    esm_gene_mat = np.hstack([tensors["mean"], tensors["max"]]).astype(np.float32)
    panel_esm_idx = np.array([esm_pos[gid] for gid in panel["hgnc_id"]], dtype=np.int64)

    y_bin = panel["lineage_is_dependent"].to_numpy(dtype=int)
    y_reg = panel["lineage_mean_chronos"].to_numpy(dtype=np.float32)

    # 5-fold 30%-homology split strictly at the gene-cluster level
    unique_genes = panel[["hgnc_id", "cluster_id", "dependency_class"]].drop_duplicates("hgnc_id")
    y_gene = unique_genes["dependency_class"].isin(["pan_essential", "selective"]).astype(int)
    gene_folds = make_homology_folds(
        unique_genes["hgnc_id"].to_numpy(),
        unique_genes["cluster_id"].to_numpy(),
        y=y_gene.to_numpy(),
        n_folds=5,
        seed=42,
    )
    gene_arr = unique_genes["hgnc_id"].to_numpy()

    # Clean 5-way ablation
    runs = [
        ("string_only", "string", "lin_only", True),
        ("expr_only", "none", "expr_only", False),
        ("expr_esm2_paralog", "none", "expr_paralog", False),
        ("string_expr_paralog", "string", "expr_paralog", True),
        ("esm2_pca_expr_paralog", "esm2_pca", "expr_paralog", True),
    ]

    out_dir = Path("/vol/results/phase4_lineage")
    out_dir.mkdir(parents=True, exist_ok=True)
    oof = panel[
        [
            "hgnc_id",
            "symbol",
            "tdl",
            "dependency_class",
            "lineage",
            "lineage_is_dependent",
            "lineage_mean_chronos",
        ]
    ].copy()

    metric_rows: list[pd.DataFrame] = []
    within_rows: list[pd.DataFrame] = []

    for name, prot_mode, ctx_mode, use_prot in runs:
        print(f"Training 5-fold homology CV for {name}...", flush=True)
        oof_prob = np.zeros(len(panel), dtype=np.float32)
        oof_reg = np.zeros(len(panel), dtype=np.float32)

        x_ctx = (
            lin_ohe
            if ctx_mode == "lin_only"
            else (x_expr_only if ctx_mode == "expr_only" else x_expr_paralog)
        )

        for fold_idx, (g_tr, g_te) in enumerate(gene_folds):
            tr_genes = gene_arr[g_tr]
            te_genes = gene_arr[g_te]
            tr_mask = panel["hgnc_id"].isin(set(tr_genes.tolist())).to_numpy()
            te_mask = panel["hgnc_id"].isin(set(te_genes.tolist())).to_numpy()

            if prot_mode == "esm2_pca":
                # Fit scaler + PCA strictly on training genes (zero leakage)
                tr_gene_idx = [esm_pos[g] for g in tr_genes]
                scaler = StandardScaler()
                pca = PCA(n_components=pca_dim, random_state=42 + fold_idx)
                pca.fit(scaler.fit_transform(esm_gene_mat[tr_gene_idx]))
                esm_proj = pca.transform(scaler.transform(esm_gene_mat)).astype(np.float32)
                xp_tr = esm_proj[panel_esm_idx[tr_mask]]
                xp_te = esm_proj[panel_esm_idx[te_mask]]
            elif prot_mode == "string":
                xp_tr = x_string[tr_mask]
                xp_te = x_string[te_mask]
            else:
                xp_tr = x_string[tr_mask]
                xp_te = x_string[te_mask]

            probs, regs = train_and_predict_fold(
                xp_tr,
                x_ctx[tr_mask],
                y_bin[tr_mask],
                y_reg[tr_mask],
                xp_te,
                x_ctx[te_mask],
                use_protein=use_prot,
                hidden_dim=128,
                epochs=epochs,
                batch_size=batch_size,
                lr=1e-3,
                weight_decay=1e-3,
                seed=42 + fold_idx,
            )
            oof_prob[te_mask] = probs
            oof_reg[te_mask] = regs
            print(f"  [{name}] finished fold {fold_idx + 1}/5", flush=True)

        oof[f"prob_{name}"] = oof_prob
        oof[f"chronos_{name}"] = oof_reg

        for subset_name, sub_df in [
            ("all_genes", oof),
            ("selective_only", oof[oof["dependency_class"].isin(["selective", "non_essential"])]),
        ]:
            ev = stratified_tdl_evaluation(
                sub_df,
                y_true_col="lineage_is_dependent",
                y_score_col=f"prob_{name}",
                tdl_col="tdl",
                n_bootstrap=0,
                seed=42,
            )
            rhos = []
            for tdl in ev["tdl"]:
                s = sub_df[sub_df["tdl"] == tdl]
                m = compute_regression_metrics(
                    s["lineage_mean_chronos"].to_numpy(), s[f"chronos_{name}"].to_numpy()
                )
                rhos.append(m["spearman_rho"])
            ev["spearman_rho"] = rhos
            ev.insert(0, "subset", subset_name)
            ev.insert(0, "model", name)
            metric_rows.append(ev)

        # Within-gene across-lineage Spearman rho on selective genes
        sel_only = oof[oof["dependency_class"] == "selective"]
        wg = _within_gene_lineage_spearman(sel_only, pred_col=f"chronos_{name}").reset_index()
        wg.insert(0, "model", name)
        within_rows.append(wg)

    metrics = pd.concat(metric_rows, ignore_index=True)
    within_df = pd.concat(within_rows, ignore_index=True)
    metrics.to_csv(out_dir / "lineage_tdl_metrics.csv", index=False)
    within_df.to_csv(out_dir / "within_gene_lineage_rho.csv", index=False)
    oof.to_parquet(out_dir / "lineage_oof.parquet", index=False)
    vol.commit()

    print("\n=== 1. Lineage-Specific AUROC (selective_only) ===")
    print(
        metrics[metrics["subset"] == "selective_only"]
        .pivot(index="model", columns="tdl", values="auroc")[["Tclin", "Tchem", "Tbio", "Tdark"]]
        .round(3)
        .to_string()
    )
    print("\n=== 2. Lineage-Specific Spearman rho (all_genes) ===")
    print(
        metrics[metrics["subset"] == "all_genes"]
        .pivot(index="model", columns="tdl", values="spearman_rho")[
            ["Tclin", "Tchem", "Tbio", "Tdark"]
        ]
        .round(3)
        .to_string()
    )
    print("\n=== 3. Within-Gene Across-24-Lineages Median Spearman rho (selective genes) ===")
    print(
        within_df.pivot(index="model", columns="tdl", values="median_rho")[
            ["Tclin", "Tchem", "Tbio", "Tdark"]
        ]
        .round(3)
        .to_string()
    )
    return "Done!"


@app.local_entrypoint()
def main(epochs: int = 12, batch_size: int = 2048, pca_dim: int = 64) -> None:
    print(train_lineage_cv.remote(epochs=epochs, batch_size=batch_size, pca_dim=pca_dim))