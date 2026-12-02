"""Tests for UniProt FASTA parsing and 1:1 canonical HGNC sequence matching."""

import gzip
from pathlib import Path

import pandas as pd

from darkdep.data.sequences import (
    load_uniprot_fasta,
    match_canonical_sequences,
    parse_uniprot_accession,
    write_hgnc_fasta,
)


def test_parse_uniprot_accession() -> None:
    assert parse_uniprot_accession(">sp|Q8N5L8|RP25L_HUMAN Putative protein") == "Q8N5L8"
    assert parse_uniprot_accession(">tr|A0A024RBG1|NUD4B_HUMAN") == "A0A024RBG1"


def test_load_match_and_write_fasta(tmp_path: Path) -> None:
    fasta_gz = tmp_path / "human.fasta.gz"
    content = ">sp|Q8N5L8|RP25L_HUMAN\nMAAAAK\nLLLLGG\n>sp|Q96BN2|TADA1_HUMAN\nMSSSSV\n"
    with gzip.open(fasta_gz, "wt", encoding="utf-8") as fh:
        fh.write(content)

    seqs = load_uniprot_fasta(fasta_gz)
    assert seqs == {"Q8N5L8": "MAAAAKLLLLGG", "Q96BN2": "MSSSSV"}

    genes = pd.DataFrame(
        [
            {
                "hgnc_id": "HGNC:1",
                "symbol": "RPP25L",
                "primary_uniprot": "Q8N5L8",
                "uniprot_ids": "Q8N5L8",
            },
            {
                "hgnc_id": "HGNC:2",
                "symbol": "TADA1",
                "primary_uniprot": "MISSING",
                "uniprot_ids": "MISSING|Q96BN2",
            },
            {
                "hgnc_id": "HGNC:3",
                "symbol": "NOSEQ",
                "primary_uniprot": pd.NA,
                "uniprot_ids": pd.NA,
            },
        ]
    )
    matched = match_canonical_sequences(genes, seqs)
    assert matched.loc[0, "seq_len"] == 12
    assert matched.loc[1, "matched_uniprot"] == "Q96BN2"
    assert matched.loc[2, "seq_len"] == 0

    out_fasta = tmp_path / "canonical.fasta"
    n_written = write_hgnc_fasta(matched, out_fasta)
    assert n_written == 2
    text = out_fasta.read_text(encoding="utf-8")
    assert ">HGNC:1 RPP25L|Q8N5L8\nMAAAAKLLLLGG\n" in text
