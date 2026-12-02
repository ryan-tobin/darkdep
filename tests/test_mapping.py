"""Tests for canonical HGNC/Entrez/UniProt/alias gene ID mapping."""

import pandas as pd

from darkdep.data.mapping import CanonicalGeneMapper


def _sample_hgnc() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "hgnc_id": "HGNC:1",
                "symbol": "RPP25L",
                "entrez_id": "138716",
                "ensembl_gene_id": "ENSG00000164967",
                "primary_uniprot": "Q8N5L8",
                "uniprot_ids": "Q8N5L8",
                "prev_symbol": "C9orf23",
                "alias_symbol": "SHARED_ALIAS",
            },
            {
                "hgnc_id": "HGNC:2",
                "symbol": "TADA1",
                "entrez_id": "117143",
                "ensembl_gene_id": "ENSG00000152382",
                "primary_uniprot": "Q96BN2",
                "uniprot_ids": "Q96BN2|Q96BN2-2",
                "prev_symbol": "TADA1L",
                "alias_symbol": "SHARED_ALIAS|UNIQUE_TADA",
            },
        ]
    )


def test_priority_resolution_and_alias_disambiguation() -> None:
    mapper = CanonicalGeneMapper(_sample_hgnc())

    # Entrez takes priority
    assert mapper.resolve(symbol="WRONG", entrez_id="138716") == ("HGNC:1", "entrez_id")
    # UniProt resolves even if symbol is stale
    assert mapper.resolve(symbol="OLD_SYM", uniprot_id="Q96BN2") == ("HGNC:2", "uniprot_id")
    # Previous symbol resolves unambiguously
    assert mapper.resolve(symbol="C9orf23") == ("HGNC:1", "prev_symbol")
    # Unique alias resolves, ambiguous shared alias is rejected
    assert mapper.resolve(symbol="UNIQUE_TADA") == ("HGNC:2", "alias_symbol")
    assert mapper.resolve(symbol="SHARED_ALIAS") == (None, "unmatched")
