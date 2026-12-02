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
from darkdep.data.mapping import CanonicalGeneMapper, load_hgnc_protein_coding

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


if __name__ == "__main__":
    app()
