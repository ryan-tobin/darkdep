"""Heavy GPU validation sweeps on Modal L40S:
1. PLM Scaling Ablation: ESM-2 650M vs. ESM-2 3B (5-fold 30% homology split)
2. 24-Fold Leave-Lineage-Out (unseen tumor type)
3. 5x4 Double Cold-Start (unseen 30% protein cluster x unseen tumor type)
4. 5-Seed Ensemble Stability on 5-fold 30% homology split
"""

from __future__ import annotations

from pathlib import Path

import modal

app = modal.App("darkdep-validation-sweeps")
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


@app.function(gpu="L40S", image=image, volumes={"/vol": vol}, timeout=7200)
def run_all_sweeps(epochs: int = 10, batch_size: int = 4096, pca_dim: int = 64) -> str:
    import numpy as np
    import pandas as pd
    from safetensors.numpy import load_file
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    from darkdep.data.lineage_dataset import LINEAGE_CTX_COLS
    from darkdep.evaluation.metrics import compute_binary_metrics, stratified_tdl_evaluation
    from darkdep.models.dual_encoder import train_and_predict_fold
    from darkdep.models.tabular import (
        ESM_PARALOG_COLS,
        EXPR_COLS,
        _cross_val_oof,
        _make_esm_context_hgb,
        _make_esm_linear,
    )
    from darkdep.splits.homology import load_mmseqs_clusters, make_homology_folds

    out_dir = Path("/vol/results/phase4_sweeps")
    out_dir.mkdir(parents=True, exist_ok=True)

    feat_df = pd.read_parquet("/vol/processed/gene_features.parquet")
    clusters_df = load_mmseqs_clusters("/vol/processed/mmseqs_30_cluster.tsv")
    panel = pd.read_parquet("/vol/processed/lineage_panel.parquet")

    idx_650 = pd.read_parquet("/vol/esm2_650m_index.parquet")
    ten_650 = load_file("/vol/esm2_650m.safetensors")
    idx_3b = pd.read_parquet("/vol/esm2_3b_index.parquet")
    ten_3b = load_file("/vol/esm2_3b.safetensors")

    pos_650 = {gid: i for i, gid in enumerate(idx_650["hgnc_id"].astype(str))}
    pos_3b = {gid: i for i, gid in enumerate(idx_3b["hgnc_id"].astype(str))}
    common_esm = set(pos_650) & set(pos_3b)

    # =========================================================================
    # 1. PLM SCALING ABLATION: ESM-2 650M vs. ESM-2 3B (5-fold 30% homology)
    # =========================================================================
    print("=== [1/4] PLM Scaling Ablation: ESM-2 650M vs. ESM-2 3B ===", flush=True)
    scaling_rows: list[pd.DataFrame] = []
    for task in ["any_essential", "selective_only"]:
        df = feat_df[feat_df["passes_coverage_qc"].fillna(False)].merge(
            clusters_df.rename(columns={"gene_id": "hgnc_id"}), on="hgnc_id", how="inner"
        )
        df = df[df["hgnc_id"].isin(common_esm)].copy()
        if task == "any_essential":
            df["y_true"] = df["dependency_class"].isin(["pan_essential", "selective"]).astype(int)
        else:
            df = df[df["dependency_class"].isin(["selective", "non_essential"])].copy()
            df["y_true"] = (df["dependency_class"] == "selective").astype(int)
        df = df.reset_index(drop=True)

        y = df["y_true"].to_numpy(dtype=int)
        folds = make_homology_folds(
            df["hgnc_id"].to_numpy(), df["cluster_id"].to_numpy(), y=y, n_folds=5, seed=42
        )

        r650 = [pos_650[g] for g in df["hgnc_id"]]
        r3b = [pos_3b[g] for g in df["hgnc_id"]]
        x_650 = np.hstack([ten_650["mean"][r650], ten_650["max"][r650]]).astype(np.float32)
        x_3b = np.hstack([ten_3b["mean"][r3b], ten_3b["max"][r3b]]).astype(np.float32)
        x_tab = df[EXPR_COLS + ESM_PARALOG_COLS].to_numpy(dtype=np.float32)

        specs = [
            ("esm2_650m_only", x_650, _make_esm_linear),
            ("esm2_3b_only", x_3b, _make_esm_linear),
            (
                "esm2_650m_expr_paralog",
                np.hstack([x_650, x_tab]).astype(np.float32),
                lambda s: _make_esm_context_hgb(x_650.shape[1], x_tab.shape[1], s),
            ),
            (
                "esm2_3b_expr_paralog",
                np.hstack([x_3b, x_tab]).astype(np.float32),
                lambda s: _make_esm_context_hgb(x_3b.shape[1], x_tab.shape[1], s),
            ),
        ]
        for name, x_mat, factory in specs:
            scores = _cross_val_oof(x_mat, y, folds, factory, seed=42)
            tmp = df[["tdl", "y_true"]].copy()
            tmp["score"] = scores
            ev = stratified_tdl_evaluation(
                tmp, y_true_col="y_true", y_score_col="score", tdl_col="tdl", n_bootstrap=0
            )
            ev.insert(0, "model", name)
            ev.insert(0, "task", task)
            scaling_rows.append(ev)
            print(f"  [{task}] finished {name}", flush=True)

    scaling_df = pd.concat(scaling_rows, ignore_index=True)
    scaling_df.to_csv(out_dir / "plm_scaling_650m_vs_3b.csv", index=False)

    # Prepare lineage panel aligned to ESM-2 650M for GPU sweeps 2, 3, 4
    panel = panel.merge(
        clusters_df.rename(columns={"gene_id": "hgnc_id"}), on="hgnc_id", how="inner"
    )
    panel = panel[panel["hgnc_id"].isin(pos_650)].reset_index(drop=True)
    esm_gene_mat = np.hstack([ten_650["mean"], ten_650["max"]]).astype(np.float32)
    panel_esm_idx = np.array([pos_650[g] for g in panel["hgnc_id"]], dtype=np.int64)

    # Lineage-agnostic context (NO lineage one-hot so unseen tumor types generalize cleanly)
    x_ctx_expr = panel[["gene_lin_expr", "gene_lin_expr_delta"]].to_numpy(dtype=np.float32)
    x_ctx_paralog = panel[LINEAGE_CTX_COLS].to_numpy(dtype=np.float32)
    lin_ohe = pd.get_dummies(panel["lineage"], prefix="lin", dtype=np.float32).to_numpy()
    x_ctx_paralog_ohe = np.hstack([x_ctx_paralog, lin_ohe])

    y_bin = panel["lineage_is_dependent"].to_numpy(dtype=int)
    y_reg = panel["lineage_mean_chronos"].to_numpy(dtype=np.float32)
    all_lineages = sorted(panel["lineage"].unique().tolist())

    # =========================================================================
    # 2. 24-FOLD LEAVE-LINEAGE-OUT (UNSEEN TUMOR TYPE)
    # =========================================================================
    print("\n=== [2/4] 24-Fold Leave-Lineage-Out (Unseen Tumor Type) ===", flush=True)
    # All genes appear in train for LLO, so fit PCA once across all panel genes
    panel_unique_idx = sorted(set(panel_esm_idx.tolist()))
    sc_all = StandardScaler()
    pca_all = PCA(n_components=pca_dim, random_state=42)
    pca_all.fit(sc_all.fit_transform(esm_gene_mat[panel_unique_idx]))
    esm_pca_all = pca_all.transform(sc_all.transform(esm_gene_mat)).astype(np.float32)
    x_prot_all = esm_pca_all[panel_esm_idx]

    llo_rows: list[dict[str, object]] = []
    sel_mask_global = panel["dependency_class"].isin(["selective", "non_essential"]).to_numpy()
    tdark_sel_mask = sel_mask_global & (panel["tdl"] == "Tdark").to_numpy()

    for lin_idx, held_lin in enumerate(all_lineages, start=1):
        te_mask = (panel["lineage"] == held_lin).to_numpy()
        tr_mask = ~te_mask
        for name, x_ctx, use_prot in [
            ("expr_only", x_ctx_expr, False),
            ("esm2_pca_expr_paralog", x_ctx_paralog, True),
        ]:
            probs, _ = train_and_predict_fold(
                x_prot_all[tr_mask],
                x_ctx[tr_mask],
                y_bin[tr_mask],
                y_reg[tr_mask],
                x_prot_all[te_mask],
                x_ctx[te_mask],
                use_protein=use_prot,
                epochs=epochs,
                batch_size=batch_size,
                lr=1e-3,
                weight_decay=1e-3,
                seed=42 + lin_idx,
            )
            te_sub_sel = sel_mask_global[te_mask]
            te_sub_tdark = tdark_sel_mask[te_mask]
            m_all = compute_binary_metrics(y_bin[te_mask][te_sub_sel], probs[te_sub_sel])
            m_tdark = compute_binary_metrics(y_bin[te_mask][te_sub_tdark], probs[te_sub_tdark])
            llo_rows.append(
                {
                    "lineage": held_lin,
                    "model": name,
                    "auroc_selective_all": m_all["auroc"],
                    "auprc_selective_all": m_all["auprc"],
                    "auroc_selective_tdark": m_tdark["auroc"],
                    "auprc_selective_tdark": m_tdark["auprc"],
                }
            )
        if lin_idx % 6 == 0 or lin_idx == len(all_lineages):
            print(f"  LLO finished {lin_idx}/{len(all_lineages)} lineages", flush=True)

    llo_df = pd.DataFrame(llo_rows)
    llo_df.to_csv(out_dir / "leave_lineage_out_24fold.csv", index=False)

    # =========================================================================
    # 3. DOUBLE COLD-START: UNSEEN 30% CLUSTER x UNSEEN TUMOR LINEAGE (5 x 4)
    # =========================================================================
    print("\n=== [3/4] Double Cold-Start (Unseen 30% Cluster x Unseen Lineage) ===", flush=True)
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
    lineage_blocks = [set(all_lineages[i::4]) for i in range(4)]

    dcs_oof = panel[
        ["hgnc_id", "tdl", "dependency_class", "lineage", "lineage_is_dependent"]
    ].copy()

    for name, x_ctx, use_prot in [
        ("expr_only", x_ctx_expr, False),
        ("esm2_pca_expr_paralog", x_ctx_paralog, True),
    ]:
        oof_prob = np.full(len(panel), np.nan, dtype=np.float32)
        for gf_idx, (g_tr, g_te) in enumerate(gene_folds):
            tr_genes = gene_arr[g_tr]
            te_genes = gene_arr[g_te]
            tr_g_mask = panel["hgnc_id"].isin(set(tr_genes.tolist())).to_numpy()
            te_g_mask = panel["hgnc_id"].isin(set(te_genes.tolist())).to_numpy()

            # Fit PCA strictly on training genes for this homology fold
            tr_gene_idx = [pos_650[g] for g in tr_genes]
            sc = StandardScaler()
            pca = PCA(n_components=pca_dim, random_state=42 + gf_idx)
            pca.fit(sc.fit_transform(esm_gene_mat[tr_gene_idx]))
            esm_proj = pca.transform(sc.transform(esm_gene_mat)).astype(np.float32)

            for lf_idx, held_lins in enumerate(lineage_blocks):
                te_l_mask = panel["lineage"].isin(held_lins).to_numpy()
                tr_mask = tr_g_mask & (~te_l_mask)
                te_mask = te_g_mask & te_l_mask

                probs, _ = train_and_predict_fold(
                    esm_proj[panel_esm_idx[tr_mask]],
                    x_ctx[tr_mask],
                    y_bin[tr_mask],
                    y_reg[tr_mask],
                    esm_proj[panel_esm_idx[te_mask]],
                    x_ctx[te_mask],
                    use_protein=use_prot,
                    epochs=epochs,
                    batch_size=batch_size,
                    lr=1e-3,
                    weight_decay=1e-3,
                    seed=100 + gf_idx * 10 + lf_idx,
                )
                oof_prob[te_mask] = probs
        dcs_oof[f"prob_{name}"] = oof_prob
        print(f"  Double Cold-Start finished {name}", flush=True)

    dcs_sel = dcs_oof[dcs_oof["dependency_class"].isin(["selective", "non_essential"])]
    dcs_metrics_list = []
    for name in ["expr_only", "esm2_pca_expr_paralog"]:
        ev = stratified_tdl_evaluation(
            dcs_sel,
            y_true_col="lineage_is_dependent",
            y_score_col=f"prob_{name}",
            tdl_col="tdl",
            n_bootstrap=0,
        )
        ev.insert(0, "model", name)
        dcs_metrics_list.append(ev)
    dcs_metrics = pd.concat(dcs_metrics_list, ignore_index=True)
    dcs_metrics.to_csv(out_dir / "double_cold_start_metrics.csv", index=False)

    # =========================================================================
    # 4. 5-SEED ENSEMBLE STABILITY (5-FOLD 30% HOMOLOGY SPLIT)
    # =========================================================================
    print("\n=== [4/4] 5-Seed Stability & Ensemble (esm2_pca_expr_paralog) ===", flush=True)
    seeds = [42, 101, 202, 303, 404]
    seed_probs = np.zeros((len(seeds), len(panel)), dtype=np.float32)
    seed_rows = []
    for s_idx, seed in enumerate(seeds):
        for gf_idx, (g_tr, g_te) in enumerate(gene_folds):
            tr_genes = gene_arr[g_tr]
            te_genes = gene_arr[g_te]
            tr_mask = panel["hgnc_id"].isin(set(tr_genes.tolist())).to_numpy()
            te_mask = panel["hgnc_id"].isin(set(te_genes.tolist())).to_numpy()

            tr_gene_idx = [pos_650[g] for g in tr_genes]
            sc = StandardScaler()
            pca = PCA(n_components=pca_dim, random_state=seed + gf_idx)
            pca.fit(sc.fit_transform(esm_gene_mat[tr_gene_idx]))
            esm_proj = pca.transform(sc.transform(esm_gene_mat)).astype(np.float32)

            probs, _ = train_and_predict_fold(
                esm_proj[panel_esm_idx[tr_mask]],
                x_ctx_paralog_ohe[tr_mask],
                y_bin[tr_mask],
                y_reg[tr_mask],
                esm_proj[panel_esm_idx[te_mask]],
                x_ctx_paralog_ohe[te_mask],
                use_protein=True,
                epochs=epochs,
                batch_size=batch_size,
                lr=1e-3,
                weight_decay=1e-3,
                seed=seed + gf_idx,
            )
            seed_probs[s_idx, te_mask] = probs

        tmp_sel = panel[sel_mask_global][["tdl", "lineage_is_dependent"]].copy()
        tmp_sel["prob"] = seed_probs[s_idx, sel_mask_global]
        ev = stratified_tdl_evaluation(
            tmp_sel, y_true_col="lineage_is_dependent", y_score_col="prob", tdl_col="tdl", n_bootstrap=0
        )
        ev.insert(0, "seed", str(seed))
        seed_rows.append(ev)
        print(f"  Finished seed {seed} ({s_idx + 1}/{len(seeds)})", flush=True)

    # Ensemble average across all 5 seeds
    ens_prob = seed_probs.mean(axis=0)
    tmp_ens = panel[sel_mask_global][["tdl", "lineage_is_dependent"]].copy()
    tmp_ens["prob"] = ens_prob[sel_mask_global]
    ev_ens = stratified_tdl_evaluation(
        tmp_ens, y_true_col="lineage_is_dependent", y_score_col="prob", tdl_col="tdl", n_bootstrap=0
    )
    ev_ens.insert(0, "seed", "ensemble_5seed")
    seed_rows.append(ev_ens)

    seed_df = pd.concat(seed_rows, ignore_index=True)
    seed_df.to_csv(out_dir / "multiseed_stability.csv", index=False)
    vol.commit()

    # Print clean summary tables
    print("\n--- [1] PLM Scaling (selective_only AUROC) ---")
    print(
        scaling_df[scaling_df["task"] == "selective_only"]
        .pivot(index="model", columns="tdl", values="auroc")[["Tclin", "Tchem", "Tbio", "Tdark"]]
        .round(3)
        .to_string()
    )
    print("\n--- [1b] PLM Scaling (any_essential AUROC) ---")
    print(
        scaling_df[scaling_df["task"] == "any_essential"]
        .pivot(index="model", columns="tdl", values="auroc")[["Tclin", "Tchem", "Tbio", "Tdark"]]
        .round(3)
        .to_string()
    )
    print("\n--- [2] 24-Fold Leave-Lineage-Out (Mean +/- SD across 24 unseen tumor types) ---")
    print(
        llo_df.groupby("model")[["auroc_selective_all", "auroc_selective_tdark", "auprc_selective_tdark"]]
        .agg(["mean", "std"])
        .round(3)
        .to_string()
    )
    print("\n--- [3] Double Cold-Start (Unseen 30% Cluster x Unseen Lineage, selective AUROC) ---")
    print(
        dcs_metrics.pivot(index="model", columns="tdl", values="auroc")[
            ["Tclin", "Tchem", "Tbio", "Tdark"]
        ]
        .round(3)
        .to_string()
    )
    print("\n--- [4] 5-Seed Stability & Ensemble (selective AUROC by TDL) ---")
    print(
        seed_df.pivot(index="seed", columns="tdl", values="auroc")[
            ["Tclin", "Tchem", "Tbio", "Tdark"]
        ]
        .round(3)
        .to_string()
    )
    return "All 4 sweeps complete!"


@app.local_entrypoint()
def main(epochs: int = 10, batch_size: int = 4096, pca_dim: int = 64) -> None:
    print(run_all_sweeps.remote(epochs=epochs, batch_size=batch_size, pca_dim=pca_dim))