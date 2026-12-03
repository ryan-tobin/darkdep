"""Command-line interface for darkdep."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
from rich.console import Console
from rich.table import Table

from darkdep import __version__
from darkdep.config import load_experiment_config, load_manifest
from darkdep.data.annotations import load_pharos_tdls
from darkdep.data.depmap import load_common_essential_symbols, summarize_depmap_genes
from darkdep.data.fetch import fetch_manifest
from darkdep.data.lineage_dataset import build_lineage_panel
from darkdep.data.mapping import CanonicalGeneMapper, load_hgnc_protein_coding
from darkdep.data.sequences import (
    load_uniprot_fasta,
    match_canonical_sequences,
    write_hgnc_fasta,
)
from darkdep.evaluation.external import (
    evaluate_oof_on_external,
    load_gnomad_constraint,
    score_unscreened_tdark_genes,
    summarize_external_screen,
)
from darkdep.evaluation.rigor import (
    paired_bootstrap_comparison,
    run_confounder_control,
    run_random_split_audit,
)
from darkdep.features.baselines import build_string_ppi_features
from darkdep.features.context import (
    compute_lineage_mean_expression,
    compute_paralog_buffering_features,
    load_depmap_expression_by_hgnc,
    summarize_gene_expression,
)
from darkdep.features.paralogs import compute_nearest_paralogs_from_embeddings
from darkdep.features.plm import DEFAULT_ESM2_MODEL, extract_esm2_embeddings
from darkdep.models.tabular import run_homology_benchmark
from darkdep.splits.homology import load_mmseqs_clusters
from darkdep.viz.figures import (
    make_figure1_streetlight,
    make_figure2_rigor_and_scaling,
    make_figure3_lineage_generalization,
    make_figure4_external_and_unscreened,
)

app = typer.Typer(help="darkdep: Dark-proteome cancer gene dependency modeling & benchmarking.")
console = Console()


@app.command()
def info() -> None:
    """Print darkdep version and environment summary."""
    console.print(f"[bold cyan]darkdep[/bold cyan] v{__version__}")


@app.command()
def fetch(
    manifest: Annotated[Path, typer.Option(help="Path to data manifest YAML.")] = Path(
        "configs/data_manifest.yaml"
    ),
    out_dir: Annotated[Path, typer.Option(help="Directory for downloaded raw files.")] = Path(
        "data/raw"
    ),
    force: Annotated[bool, typer.Option(help="Re-download files even if cached.")] = False,
) -> None:
    """Download pinned open-access datasets and write a SHA-256 provenance receipt."""
    spec = load_manifest(manifest)
    receipt = fetch_manifest(spec, out_dir, force=force)
    table = Table(title="darkdep Fetch Summary")
    table.add_column("Source")
    table.add_column("Filename")
    table.add_column("Status")
    table.add_column("SHA-256 (prefix)")
    for item in receipt["files"]:
        table.add_row(
            str(item["name"]),
            str(item["filename"]),
            str(item["status"]),
            str(item["sha256"])[:12],
        )
    console.print(table)


@app.command("build-gene-table")
def build_gene_table(
    raw_dir: Annotated[Path, typer.Option(help="Directory with raw downloaded files.")] = Path(
        "data/raw"
    ),
    out_dir: Annotated[Path, typer.Option(help="Directory for processed parquet tables.")] = Path(
        "data/processed"
    ),
    config: Annotated[Path, typer.Option(help="Experiment config YAML.")] = Path(
        "configs/experiment_default.yaml"
    ),
) -> None:
    """Build canonical 1:1 HGNC/Pharos/DepMap gene table with library-coverage QC."""
    cfg = load_experiment_config(config)
    out_dir.mkdir(parents=True, exist_ok=True)

    hgnc_df = load_hgnc_protein_coding(raw_dir / "hgnc_complete_set.txt")
    mapper = CanonicalGeneMapper(hgnc_df)

    pharos_df = load_pharos_tdls(raw_dir / "pharos_tdls.csv", mapper=mapper)
    common_ess = load_common_essential_symbols(raw_dir / "CRISPRInferredCommonEssentials.csv")
    model_df = pd.read_csv(raw_dir / "Model.csv")
    dep_df = pd.read_csv(raw_dir / "CRISPRGeneDependency.csv", index_col=0)
    eff_df = pd.read_csv(raw_dir / "CRISPRGeneEffect.csv", index_col=0)

    depmap_summary = summarize_depmap_genes(
        dep_df=dep_df,
        eff_df=eff_df,
        model_df=model_df,
        common_essential_symbols=common_ess,
        qc=cfg.depmap,
        mapper=mapper,
    )
    depmap_dedup = (
        depmap_summary.dropna(subset=["hgnc_id"])
        .sort_values("n_valid_lines", ascending=False)
        .drop_duplicates(subset=["hgnc_id"], keep="first")
    )

    canonical = hgnc_df.merge(
        pharos_df[["hgnc_id", "tdl", "idg_family", "pharos_novelty", "pharos_match_method"]],
        on="hgnc_id",
        how="left",
    ).merge(depmap_dedup, on="hgnc_id", how="left")
    canonical["screened_in_depmap"] = canonical["dependency_class"].notna()
    canonical["dependency_class"] = canonical["dependency_class"].fillna("unscreened")

    out_path = out_dir / "canonical_genes.parquet"
    canonical.to_parquet(out_path, index=False)
    console.print(
        f"Wrote {len(canonical):,} canonical protein-coding genes to [green]{out_path}[/green]."
    )


@app.command("build-fasta")
def build_fasta(
    raw_dir: Annotated[Path, typer.Option(help="Directory with raw UniProt FASTA.")] = Path(
        "data/raw"
    ),
    processed_dir: Annotated[
        Path, typer.Option(help="Directory containing canonical_genes.parquet")
    ] = Path("data/processed"),
) -> None:
    """Match UniProt human reference proteome 1:1 to canonical HGNC genes and write FASTA."""
    genes_path = processed_dir / "canonical_genes.parquet"
    fasta_gz = raw_dir / "UP000005640_9606.fasta.gz"

    genes = pd.read_parquet(genes_path)
    uniprot_seqs = load_uniprot_fasta(fasta_gz)
    seq_df = match_canonical_sequences(genes, uniprot_seqs)

    out_fasta = processed_dir / "canonical_proteins.fasta"
    n_written = write_hgnc_fasta(seq_df, out_fasta)

    meta_path = processed_dir / "canonical_sequences.parquet"
    seq_df.drop(columns=["sequence"]).to_parquet(meta_path, index=False)

    console.print(
        f"Matched [green]{n_written:,}[/green] / {len(genes):,} canonical genes "
        f"-> {out_fasta} & {meta_path}"
    )


@app.command("embed-esm2")
def embed_esm2(
    fasta: Annotated[Path, typer.Option(help="Canonical HGNC protein FASTA.")] = Path(
        "data/processed/canonical_proteins.fasta"
    ),
    out_dir: Annotated[Path, typer.Option(help="Output directory for embeddings.")] = Path(
        "data/embeddings"
    ),
    model_id: Annotated[
        str, typer.Option(help="HuggingFace ESM-2 model identifier.")
    ] = DEFAULT_ESM2_MODEL,
    stem: Annotated[str, typer.Option(help="Output filename stem.")] = "esm2_650m",
    batch_size: Annotated[int, typer.Option(help="Batch size for GPU inference.")] = 8,
) -> None:
    """Extract ESM-2 mean & max protein embeddings (run once on a GPU)."""
    tensors_path, index_path = extract_esm2_embeddings(
        fasta,
        out_dir,
        model_id=model_id,
        stem=stem,
        batch_size=batch_size,
    )
    console.print(f"Saved ESM-2 embeddings to [green]{tensors_path}[/green] & {index_path}")


@app.command("build-features")
def build_features(
    raw_dir: Annotated[Path, typer.Option(help="Directory with raw downloaded files.")] = Path(
        "data/raw"
    ),
    processed_dir: Annotated[
        Path, typer.Option(help="Directory with canonical_genes.parquet and MMseqs2 outputs.")
    ] = Path("data/processed"),
    embeddings_dir: Annotated[
        Path, typer.Option(help="Directory with cached ESM-2 safetensors.")
    ] = Path("data/embeddings"),
    config: Annotated[Path, typer.Option(help="Experiment config YAML.")] = Path(
        "configs/experiment_default.yaml"
    ),
) -> None:
    """Build expression, ESM-2 vs. MMseqs2 paralog-buffering, and STRING baseline features."""
    from safetensors.numpy import load_file

    cfg = load_experiment_config(config)
    hgnc_df = load_hgnc_protein_coding(raw_dir / "hgnc_complete_set.txt")
    mapper = CanonicalGeneMapper(hgnc_df)
    genes_df = pd.read_parquet(processed_dir / "canonical_genes.parquet")
    model_df = pd.read_csv(raw_dir / "Model.csv")

    # 1. DepMap expression summaries + per-lineage expression matrix
    expr_df = load_depmap_expression_by_hgnc(
        raw_dir / "OmicsExpressionProteinCodingGenesTPMLogp1.csv", mapper
    )
    expr_stats = summarize_gene_expression(expr_df)
    lin_expr = compute_lineage_mean_expression(
        expr_df, model_df, min_lineage_lines=cfg.depmap.min_lineage_cell_lines
    )
    lin_expr.to_parquet(processed_dir / "lineage_expression.parquet")

    # 2. ESM-2 nearest paralogs + paralog-buffering features
    esm_idx = pd.read_parquet(embeddings_dir / "esm2_650m_index.parquet")
    esm_mean = load_file(str(embeddings_dir / "esm2_650m.safetensors"))["mean"]
    esm_paralogs = compute_nearest_paralogs_from_embeddings(
        esm_idx["hgnc_id"].astype(str).tolist(), esm_mean, top_k=3
    )
    esm_paralogs.to_parquet(processed_dir / "esm2_nearest_paralogs.parquet", index=False)
    esm_buf = compute_paralog_buffering_features(
        expr_df, esm_paralogs, prefix="esm", sim_col="cosine_similarity"
    )

    # 3. MMseqs2 sequence-paralog baseline buffering features
    mmseqs_cols = [
        "gene_id",
        "paralog_gene_id",
        "pident",
        "alnlen",
        "qcov",
        "tcov",
        "evalue",
        "bits",
    ]
    seq_paralogs = pd.read_csv(
        processed_dir / "mmseqs_paralogs.tsv", sep="\t", header=None, names=mmseqs_cols
    ).sort_values(["gene_id", "bits"], ascending=[True, False])
    seq_buf = compute_paralog_buffering_features(
        expr_df, seq_paralogs, prefix="seq", sim_col="pident"
    )

    # 4. STRING v12.0 PPI degree & spectral SVD baseline
    string_deg, string_svd = build_string_ppi_features(
        raw_dir / "9606.protein.info.v12.0.txt.gz",
        raw_dir / "9606.protein.links.v12.0.txt.gz",
        genes_df["hgnc_id"].astype(str).tolist(),
        mapper,
        seed=cfg.seed,
    )
    string_svd.to_parquet(processed_dir / "string_svd.parquet", index=False)

    # Merge into unified gene feature table
    feat_df = (
        genes_df[["hgnc_id", "symbol", "tdl", "dependency_class", "passes_coverage_qc"]]
        .merge(expr_stats, on="hgnc_id", how="left")
        .merge(esm_buf, on="hgnc_id", how="left")
        .merge(seq_buf, on="hgnc_id", how="left")
        .merge(string_deg, on="hgnc_id", how="left")
    )
    out_path = processed_dir / "gene_features.parquet"
    feat_df.to_parquet(out_path, index=False)
    console.print(f"Built unified features for [green]{len(feat_df):,}[/green] genes -> {out_path}")


@app.command("run-benchmark")
def run_benchmark(
    processed_dir: Annotated[
        Path, typer.Option(help="Directory with gene_features.parquet and MMseqs2 clusters.")
    ] = Path("data/processed"),
    embeddings_dir: Annotated[
        Path, typer.Option(help="Directory with cached ESM-2 safetensors.")
    ] = Path("data/embeddings"),
    results_dir: Annotated[
        Path, typer.Option(help="Directory for benchmark metrics and OOF predictions.")
    ] = Path("results/phase3_benchmark"),
    clusters_file: Annotated[
        str, typer.Option(help="MMseqs2 cluster TSV filename inside processed_dir.")
    ] = "mmseqs_30_cluster.tsv",
    config: Annotated[Path, typer.Option(help="Experiment config YAML.")] = Path(
        "configs/experiment_default.yaml"
    ),
) -> None:
    """Run leakage-free 5-fold homology-split Go/No-Go benchmark stratified by Pharos TDL."""
    from safetensors.numpy import load_file

    cfg = load_experiment_config(config)
    results_dir.mkdir(parents=True, exist_ok=True)

    feat_df = pd.read_parquet(processed_dir / "gene_features.parquet")
    svd_df = pd.read_parquet(processed_dir / "string_svd.parquet")
    clusters_df = load_mmseqs_clusters(processed_dir / clusters_file)
    esm_idx = pd.read_parquet(embeddings_dir / "esm2_650m_index.parquet")
    tensors = load_file(str(embeddings_dir / "esm2_650m.safetensors"))

    all_metrics: list[pd.DataFrame] = []
    for task in ["any_essential", "selective_only"]:
        metrics_df, oof_df = run_homology_benchmark(
            feat_df=feat_df,
            string_svd_df=svd_df,
            clusters_df=clusters_df,
            esm_hgnc_ids=esm_idx["hgnc_id"].astype(str).tolist(),
            esm_mean=tensors["mean"],
            esm_max=tensors["max"],
            task=task,
            n_folds=cfg.splits.n_folds,
            n_bootstrap=cfg.evaluation.n_bootstrap,
            seed=cfg.seed,
        )
        all_metrics.append(metrics_df)
        oof_df.to_parquet(results_dir / f"oof_{task}.parquet", index=False)

        pivot = metrics_df.pivot(index="model", columns="tdl", values="auroc")[
            ["Tclin", "Tchem", "Tbio", "Tdark"]
        ]
        table = Table(title=f"AUROC by Pharos TDL — {task} ({clusters_file})")
        table.add_column("Model")
        for col in ["Tclin", "Tchem", "Tbio", "Tdark"]:
            table.add_column(col, justify="right")
        for model_name, row in pivot.iterrows():
            table.add_row(str(model_name), *[f"{row[c]:.3f}" for c in pivot.columns])
        console.print(table)

    combined = pd.concat(all_metrics, ignore_index=True)
    out_path = results_dir / "benchmark_tdl_metrics.parquet"
    combined.to_parquet(out_path, index=False)
    combined.to_csv(results_dir / "benchmark_tdl_metrics.csv", index=False)
    console.print(f"Saved full metrics + 95% CIs to [green]{out_path}[/green]")

@app.command("build-lineage-panel")
def build_lineage_panel_cmd(
    raw_dir: Annotated[
        Path, typer.Option(help="Directory with raw DepMap files.")
    ] = Path("data/raw"),
    processed_dir: Annotated[
        Path, typer.Option(help="Directory with processed parquet tables.")
    ] = Path("data/processed"),
    config: Annotated[
        Path, typer.Option(help="Experiment config YAML.")
    ] = Path("configs/experiment_default.yaml"),
) -> None:
    """Build the (gene x tumor_lineage) panel table for lineage-specific dual-encoder training."""
    cfg = load_experiment_config(config)
    hgnc_df = load_hgnc_protein_coding(raw_dir / "hgnc_complete_set.txt")
    mapper = CanonicalGeneMapper(hgnc_df)

    panel = build_lineage_panel(
        dep_df=pd.read_csv(raw_dir / "CRISPRGeneDependency.csv", index_col=0),
        eff_df=pd.read_csv(raw_dir / "CRISPRGeneEffect.csv", index_col=0),
        model_df=pd.read_csv(raw_dir / "Model.csv"),
        lineage_expr_df=pd.read_parquet(processed_dir / "lineage_expression.parquet"),
        esm_paralogs_df=pd.read_parquet(processed_dir / "esm2_nearest_paralogs.parquet"),
        canonical_genes_df=pd.read_parquet(processed_dir / "canonical_genes.parquet"),
        mapper=mapper,
        qc=cfg.depmap,
    )
    out_path = processed_dir / "lineage_panel.parquet"
    panel.to_parquet(out_path, index=False)
    console.print(
        f"Wrote [green]{len(panel):,}[/green] (gene x lineage) rows across "
        f"{panel['lineage'].nunique()} lineages -> {out_path}"
    )

@app.command("run-rigor-audit")
def run_rigor_audit(
    processed_dir: Annotated[
        Path, typer.Option(help="Directory with processed parquet tables and MMseqs2 clusters.")
    ] = Path("data/processed"),
    embeddings_dir: Annotated[
        Path, typer.Option(help="Directory with cached ESM-2 safetensors.")
    ] = Path("data/embeddings"),
    phase3_dir: Annotated[
        Path, typer.Option(help="Directory with Phase 3 OOF predictions.")
    ] = Path("results/phase3_benchmark"),
    phase4_dir: Annotated[
        Path, typer.Option(help="Directory with Phase 4 lineage OOF predictions.")
    ] = Path("results/phase4_lineage"),
    out_dir: Annotated[
        Path, typer.Option(help="Output directory for rigor audit tables.")
    ] = Path("results/phase4_rigor"),
) -> None:
    """Run paired bootstrap p-values, random-vs-homology leakage audit, and confounder controls."""
    from safetensors.numpy import load_file

    out_dir.mkdir(parents=True, exist_ok=True)
    oof_sel = pd.read_parquet(phase3_dir / "oof_selective_only.parquet")
    oof_lin = pd.read_parquet(phase4_dir / "lineage_oof.parquet")
    feat_df = pd.read_parquet(processed_dir / "gene_features.parquet")
    seq_df = pd.read_parquet(processed_dir / "canonical_sequences.parquet")

    # 1. Paired bootstrap tests on Tdark (Phase 3 gene-level & Phase 4 gene-clustered lineage-level)
    p_rows: list[dict[str, object]] = []
    tdark_p3 = oof_sel[oof_sel["tdl"] == "Tdark"].reset_index(drop=True)
    for model_a, model_b in [
        ("score_esm2_expr_paralog", "score_string_ppi"),
        ("score_esm2_expr_paralog", "score_expr_only"),
        ("score_esm2_expr_paralog", "score_expr_seq_paralog"),
        ("score_esm2_only", "score_string_ppi"),
    ]:
        res = paired_bootstrap_comparison(
            tdark_p3, y_true_col="y_true", score_a_col=model_a, score_b_col=model_b,
            n_bootstrap=2000
        )
        p_rows.append({"scope": "phase3_gene_Tdark", "model_a": model_a, "model_b": model_b, **res})

    tdark_p4 = oof_lin[
        (oof_lin["tdl"] == "Tdark")
        & (oof_lin["dependency_class"].isin(["selective", "non_essential"]))
    ].reset_index(drop=True)
    for model_a, model_b in [
        ("prob_esm2_pca_expr_paralog", "prob_string_only"),
        ("prob_esm2_pca_expr_paralog", "prob_expr_only"),
        ("prob_esm2_pca_expr_paralog", "prob_string_expr_paralog"),
    ]:
        res = paired_bootstrap_comparison(
            tdark_p4,
            y_true_col="lineage_is_dependent",
            score_a_col=model_a,
            score_b_col=model_b,
            group_col="hgnc_id",
            n_bootstrap=1000,
        )
        p_rows.append(
            {"scope": "phase4_lineage_Tdark", "model_a": model_a, "model_b": model_b, **res}
        )

    p_df = pd.DataFrame(p_rows)
    p_df.to_csv(out_dir / "paired_bootstrap_tdark.csv", index=False)

    t1 = Table(title="Paired Bootstrap Tests on Tdark (Selective Essentiality)")
    for col in ["scope", "model_a", "model_b", "delta_auroc", "p_auroc", "delta_auprc", "p_auprc"]:
        t1.add_column(col)
    for r in p_df.itertuples(index=False):
        t1.add_row(
            str(r.scope),
            str(r.model_a),
            str(r.model_b),
            f"{r.delta_auroc:+.3f} [{r.delta_auroc_ci_lo:+.3f}, {r.delta_auroc_ci_hi:+.3f}]",
            f"{r.p_auroc:.4g}",
            f"{r.delta_auprc:+.3f}",
            f"{r.p_auprc:.4g}",
        )
    console.print(t1)

    # 2. Homology-leakage inflation audit (random 5-fold vs 30%-homology 5-fold)
    svd_df = pd.read_parquet(processed_dir / "string_svd.parquet")
    clusters_df = load_mmseqs_clusters(processed_dir / "mmseqs_30_cluster.tsv")
    esm_idx = pd.read_parquet(embeddings_dir / "esm2_650m_index.parquet")
    tensors = load_file(str(embeddings_dir / "esm2_650m.safetensors"))

    rand_df = run_random_split_audit(
        feat_df=feat_df,
        string_svd_df=svd_df,
        clusters_df=clusters_df,
        esm_hgnc_ids=esm_idx["hgnc_id"].astype(str).tolist(),
        esm_mean=tensors["mean"],
        esm_max=tensors["max"],
        task="selective_only",
    )
    hom_df = pd.read_parquet(phase3_dir / "benchmark_tdl_metrics.parquet")
    hom_df = hom_df[hom_df["task"] == "selective_only"][["model", "tdl", "auroc"]].rename(
        columns={"auroc": "auroc_homology30"}
    )
    leak_cmp = rand_df[["model", "tdl", "auroc", "pct_test_genes_homolog_leaked"]].rename(
        columns={"auroc": "auroc_random"}
    ).merge(hom_df, on=["model", "tdl"], how="inner")
    leak_cmp["inflation_delta"] = leak_cmp["auroc_random"] - leak_cmp["auroc_homology30"]
    leak_cmp.to_csv(out_dir / "homology_leakage_audit.csv", index=False)

    console.print(
        f"\n[bold]Random-split homolog leakage:[/bold] "
        f"{leak_cmp['pct_test_genes_homolog_leaked'].iloc[0]:.1f}% of test genes \
          share a >=30% cluster with train!"
    )
    console.print(
        leak_cmp.pivot(index="model", columns="tdl", values="inflation_delta")[
            ["Tclin", "Tchem", "Tbio", "Tdark"]
        ]
        .round(3)
        .to_string()
    )

    # 3. Confounder control (protein length + mean expression)
    cov_rows = []
    for sc in ["score_esm2_only", "score_esm2_expr_paralog"]:
        c_res = run_confounder_control(oof_sel, feat_df, seq_df, score_col=sc, tdl_filter="Tdark")
        cov_rows.append({"model": sc, **c_res})
    cov_df = pd.DataFrame(cov_rows)
    cov_df.to_csv(out_dir / "confounder_control_tdark.csv", index=False)
    console.print("\n[bold]Confounder Control on Tdark (log seq_len + expr_mean):[/bold]")
    console.print(cov_df.round(3).to_string(index=False))

@app.command("run-external-validation")
def run_external_validation(
    raw_dir: Annotated[
        Path, typer.Option(help="Directory with raw downloaded external datasets.")
    ] = Path("data/raw"),
    processed_dir: Annotated[
        Path, typer.Option(help="Directory with processed parquet tables.")
    ] = Path("data/processed"),
    embeddings_dir: Annotated[
        Path, typer.Option(help="Directory with cached ESM-2 safetensors.")
    ] = Path("data/embeddings"),
    phase3_dir: Annotated[
        Path, typer.Option(help="Directory with Phase 3 OOF predictions.")
    ] = Path("results/phase3_benchmark"),
    out_dir: Annotated[
        Path, typer.Option(help="Output directory for Phase 5 external validation & triage.")
    ] = Path("results/phase5_external"),
) -> None:
    """Validate OOF predictions on DEMETER2 RNAi & Sanger Score and triage unscreened Tdark genes."""
    from safetensors.numpy import load_file

    out_dir.mkdir(parents=True, exist_ok=True)
    hgnc_df = load_hgnc_protein_coding(raw_dir / "hgnc_complete_set.txt")
    mapper = CanonicalGeneMapper(hgnc_df)

    oof_any = pd.read_parquet(phase3_dir / "oof_any_essential.parquet")
    score_cols = [
        "score_string_ppi",
        "score_expr_only",
        "score_expr_seq_paralog",
        "score_esm2_only",
        "score_esm2_expr_paralog",
    ]

    ext_frames: list[pd.DataFrame] = []
    # 1. Cross-modality validation: DEMETER2 Combined RNAi
    d2_path = raw_dir / "D2_combined_gene_dep_scores.csv"
    if d2_path.exists():
        d2_sum = summarize_external_screen(d2_path, mapper, genes_in_rows=True)
        ev_d2 = evaluate_oof_on_external(
            oof_any, d2_sum, source_name="DEMETER2_RNAi", score_cols=score_cols
        )
        ext_frames.append(ev_d2)
        console.print("\n[bold]External Validation — DEMETER2 RNAi (AUROC by TDL):[/bold]")
        console.print(
            ev_d2.pivot(index="model", columns="tdl", values="auroc")[
                ["Tclin", "Tchem", "Tbio", "Tdark"]
            ]
            .round(3)
            .to_string()
        )

    # 2. Cross-consortium validation: Wellcome Sanger Project Score (KY library)
    sanger_path = raw_dir / "sanger_score_chronos.csv"
    if sanger_path.exists():
        sanger_sum = summarize_external_screen(sanger_path, mapper, genes_in_rows=False)
        ev_sanger = evaluate_oof_on_external(
            oof_any, sanger_sum, source_name="Sanger_ProjectScore", score_cols=score_cols
        )
        ext_frames.append(ev_sanger)
        console.print("\n[bold]External Validation — Sanger Project Score (AUROC by TDL):[/bold]")
        console.print(
            ev_sanger.pivot(index="model", columns="tdl", values="auroc")[
                ["Tclin", "Tchem", "Tbio", "Tdark"]
            ]
            .round(3)
            .to_string()
        )

    if ext_frames:
        pd.concat(ext_frames, ignore_index=True).to_csv(
            out_dir / "external_screen_validation.csv", index=False
        )

    # 3. Score unscreened Tdark genes + orthogonal gnomAD v4.1 LOEUF evolutionary constraint check
    gnomad_df = load_gnomad_constraint(raw_dir / "gnomad.v4.1.constraint_metrics.tsv", mapper)
    feat_df = pd.read_parquet(processed_dir / "gene_features.parquet")
    canonical_df = pd.read_parquet(processed_dir / "canonical_genes.parquet")
    esm_paralogs = pd.read_parquet(processed_dir / "esm2_nearest_paralogs.parquet")
    esm_idx = pd.read_parquet(embeddings_dir / "esm2_650m_index.parquet")
    tensors = load_file(str(embeddings_dir / "esm2_650m.safetensors"))

    unscreened_df, gnomad_stats = score_unscreened_tdark_genes(
        feat_df=feat_df,
        esm_hgnc_ids=esm_idx["hgnc_id"].astype(str).tolist(),
        esm_mean=tensors["mean"],
        esm_max=tensors["max"],
        gnomad_df=gnomad_df,
        esm_paralogs_df=esm_paralogs,
        canonical_genes_df=canonical_df,
    )
    unscreened_df.to_csv(out_dir / "unscreened_tdark_ranked.csv", index=False)
    pd.DataFrame([gnomad_stats]).to_csv(out_dir / "unscreened_tdark_gnomad_validation.csv", index=False)

    console.print("\n[bold]Unscreened Tdark Evolutionary Constraint Validation (gnomAD v4.1 LOEUF):[/bold]")
    for k, v in gnomad_stats.items():
        console.print(f"  {k}: {v:.4g}")

    console.print("\n[bold]Top 15 Predicted Unscreened Tdark Cancer Dependency Candidates:[/bold]")
    show_cols = [
        "symbol",
        "pred_prob_esm2_expr_paralog",
        "pred_prob_esm2_only",
        "loeuf",
        "pli",
        "expr_mean",
        "top_paralog_symbol",
        "top_paralog_cos_sim",
        "esm_buffering_vuln_frac",
    ]
    console.print(unscreened_df[show_cols].head(15).round(3).to_string(index=False))

@app.command("make-figures")
def make_figures(
    processed_dir: Annotated[
        Path, typer.Option(help="Directory with processed parquet tables.")
    ] = Path("data/processed"),
    results_dir: Annotated[
        Path, typer.Option(help="Root results directory containing phase3/4/5 outputs.")
    ] = Path("results"),
    out_dir: Annotated[
        Path, typer.Option(help="Output directory for PNG/PDF publication figures.")
    ] = Path("results/figures"),
) -> None:
    """Generate publication-ready Figures 1-4 (300-DPI PNG + PDF) from saved metric tables."""
    make_figure1_streetlight(
        canonical_genes_path=processed_dir / "canonical_genes.parquet",
        phase3_metrics_path=results_dir / "phase3_benchmark/benchmark_tdl_metrics.csv",
        rigor_boot_path=results_dir / "phase4_rigor/paired_bootstrap_tdark.csv",
        out_dir=out_dir,
    )
    make_figure2_rigor_and_scaling(
        leakage_path=results_dir / "phase4_rigor/homology_leakage_audit.csv",
        scaling_path=results_dir / "phase4_sweeps/plm_scaling_650m_vs_3b.csv",
        confounder_path=results_dir / "phase4_rigor/confounder_control_tdark.csv",
        out_dir=out_dir,
    )
    make_figure3_lineage_generalization(
        lineage_metrics_path=results_dir / "phase4_lineage/lineage_tdl_metrics.csv",
        dcs_path=results_dir / "phase4_sweeps/double_cold_start_metrics.csv",
        llo_path=results_dir / "phase4_sweeps/leave_lineage_out_24fold.csv",
        out_dir=out_dir,
    )
    make_figure4_external_and_unscreened(
        ext_val_path=results_dir / "phase5_external/external_screen_validation.csv",
        unscreened_path=results_dir / "phase5_external/unscreened_tdark_ranked.csv",
        gnomad_val_path=results_dir / "phase5_external/unscreened_tdark_gnomad_validation.csv",
        out_dir=out_dir,
    )

    # Also export curated expressed unscreened Tdark Table 2 for the manuscript
    un = pd.read_csv(results_dir / "phase5_external/unscreened_tdark_ranked.csv")
    expressed_top = (
        un[un["expr_mean"] >= 1.0]
        .sort_values("pred_prob_esm2_expr_paralog", ascending=False)
        .head(25)
    )
    expressed_top.to_csv(out_dir / "table2_top25_expressed_unscreened_tdark.csv", index=False)
    console.print(f"Generated Figures 1-4 (PNG+PDF) & Table 2 -> [green]{out_dir}[/green]")

if __name__ == "__main__":
    app()
