"""Tests for DepMap column parsing, library-coverage QC, and selectivity labeling."""

import numpy as np
import pandas as pd

from darkdep.config import DepMapQCConfig
from darkdep.data.depmap import parse_depmap_gene_column, summarize_depmap_genes


def test_parse_depmap_gene_column() -> None:
    assert parse_depmap_gene_column("RPP25L (138716)") == ("RPP25L", "138716")
    assert parse_depmap_gene_column("NO_ENTREZ") == ("NO_ENTREZ", None)


def test_summarize_depmap_catches_partial_library_and_lineage_enrichment() -> None:
    n_lines = 40
    model_ids = [f"ACH-{i:06d}" for i in range(n_lines)]
    lineages = ["CNS/Brain"] * 15 + ["Lung"] * 15 + ["Skin"] * 10
    model_df = pd.DataFrame({"ModelID": model_ids, "OncotreeLineage": lineages})

    # Gene A: pan-essential across all 40 lines
    dep_a = np.full(n_lines, 0.95)
    eff_a = np.full(n_lines, -1.0)

    # Gene B: selective & CNS/Brain-enriched (12/15 in Brain, 0/25 elsewhere)
    dep_b = np.array([0.85] * 12 + [0.05] * 3 + [0.05] * 25)
    eff_b = np.array([-0.70] * 12 + [-0.05] * 3 + [-0.05] * 25)

    # Gene C: partial library (only 15 non-NaN lines) -> must fail coverage QC
    dep_c = np.array([0.90] * 12 + [0.05] * 3 + [np.nan] * 25)
    eff_c = np.array([-0.60] * 12 + [-0.05] * 3 + [np.nan] * 25)

    dep_df = pd.DataFrame(
        {"PAN (1)": dep_a, "SEL (2)": dep_b, "PARTIAL (3)": dep_c},
        index=model_ids,
    )
    eff_df = pd.DataFrame(
        {"PAN (1)": eff_a, "SEL (2)": eff_b, "PARTIAL (3)": eff_c},
        index=model_ids,
    )

    qc = DepMapQCConfig(
        min_valid_cell_lines=30,
        min_lineage_cell_lines=10,
        selective_min_cell_lines=5,
    )
    summary = summarize_depmap_genes(
        dep_df=dep_df,
        eff_df=eff_df,
        model_df=model_df,
        common_essential_symbols={"PAN"},
        qc=qc,
    ).set_index("depmap_symbol")

    assert summary.loc["PAN", "dependency_class"] == "pan_essential"
    assert bool(summary.loc["PAN", "passes_coverage_qc"]) is True

    assert summary.loc["SEL", "dependency_class"] == "selective"
    assert summary.loc["SEL", "best_lineage"] == "CNS/Brain"
    assert bool(summary.loc["SEL", "is_lineage_enriched"]) is True

    # PARTIAL has only 15 valid lines (< 30): fails coverage QC and cannot be lineage-enriched
    assert bool(summary.loc["PARTIAL", "passes_coverage_qc"]) is False
    assert bool(summary.loc["PARTIAL", "is_lineage_enriched"]) is False
