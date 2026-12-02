"""Tests for paralog-buffering expression features and STRING PPI baselines."""

import gzip
from pathlib import Path

import numpy as np
import pandas as pd

from darkdep.data.mapping import CanonicalGeneMapper
from darkdep.features.baselines import build_string_ppi_features
from darkdep.features.context import compute_paralog_buffering_features


def test_paralog_buffering_detects_low_paralog_vulnerability() -> None:
    # G1 is expressed everywhere; its paralog G2 is silenced in half the cell lines
    expr = pd.DataFrame(
        {
            "HGNC:1": [5.0, 5.0, 5.0, 5.0],
            "HGNC:2": [0.1, 0.2, 4.5, 4.8],
            "HGNC:3": [3.0, 3.0, 3.0, 3.0],
        },
        index=["ACH-1", "ACH-2", "ACH-3", "ACH-4"],
    )
    pairs = pd.DataFrame(
        [
            {"gene_id": "HGNC:1", "paralog_gene_id": "HGNC:1", "cosine_similarity": 1.0},
            {"gene_id": "HGNC:1", "paralog_gene_id": "HGNC:2", "cosine_similarity": 0.92},
        ]
    )
    buf = compute_paralog_buffering_features(
        expr, pairs, prefix="esm", sim_col="cosine_similarity"
    ).set_index("hgnc_id")

    assert buf.loc["HGNC:1", "esm_has_paralog"] == 1
    assert np.isclose(buf.loc["HGNC:1", "esm_paralog_sim"], 0.92)
    assert np.isclose(buf.loc["HGNC:1", "esm_buffering_vuln_frac"], 0.5)
    assert buf.loc["HGNC:3", "esm_has_paralog"] == 0


def test_string_ppi_features_assigns_zero_to_unannotated_tdark(tmp_path: Path) -> None:
    hgnc = pd.DataFrame(
        [
            {
                "hgnc_id": f"HGNC:{i}",
                "symbol": f"G{i}",
                "entrez_id": str(i),
                "ensembl_gene_id": f"ENSG{i}",
                "primary_uniprot": f"P{i}",
                "uniprot_ids": f"P{i}",
                "prev_symbol": pd.NA,
                "alias_symbol": pd.NA,
            }
            for i in range(1, 6)
        ]
    )
    mapper = CanonicalGeneMapper(hgnc)

    info_gz = tmp_path / "info.txt.gz"
    with gzip.open(info_gz, "wt", encoding="utf-8") as fh:
        fh.write("#string_protein_id\tpreferred_name\n")
        for i in range(1, 5):  # G5 is unannotated Tdark (absent from STRING)
            fh.write(f"9606.ENSP{i}\tG{i}\n")

    links_gz = tmp_path / "links.txt.gz"
    with gzip.open(links_gz, "wt", encoding="utf-8") as fh:
        fh.write("protein1 protein2 combined_score\n")
        fh.write("9606.ENSP1 9606.ENSP2 900\n")
        fh.write("9606.ENSP2 9606.ENSP3 800\n")
        fh.write("9606.ENSP3 9606.ENSP4 400\n")  # below min_score=700

    deg, svd = build_string_ppi_features(
        info_gz,
        links_gz,
        [f"HGNC:{i}" for i in range(1, 6)],
        mapper,
        min_score=700,
        svd_dim=2,
    )
    deg = deg.set_index("hgnc_id")
    svd = svd.set_index("hgnc_id")

    assert deg.loc["HGNC:2", "string_degree"] == 2
    assert deg.loc["HGNC:4", "string_degree"] == 0
    assert deg.loc["HGNC:5", "string_degree"] == 0
    assert np.allclose(svd.loc["HGNC:5"].to_numpy(), 0.0)
