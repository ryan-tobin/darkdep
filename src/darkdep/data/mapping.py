"""Canonical 1:1 gene ID mapping using the HGNC complete set."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED_HGNC_COLS = [
    "hgnc_id",
    "symbol",
    "status",
    "locus_group",
    "entrez_id",
    "ensembl_gene_id",
    "uniprot_ids",
    "prev_symbol",
    "alias_symbol",
]


def load_hgnc_protein_coding(path: Path | str) -> pd.DataFrame:
    """Load approved human protein-coding genes from the HGNC complete set TSV."""
    df = pd.read_csv(path, sep="\t", dtype=str, low_memory=False)
    missing = [c for c in REQUIRED_HGNC_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"HGNC file missing required columns: {missing}")

    pc = df[(df["status"] == "Approved") & (df["locus_group"] == "protein-coding gene")].copy()
    pc["entrez_id"] = pc["entrez_id"].str.strip().replace({"": pd.NA})
    pc["ensembl_gene_id"] = pc["ensembl_gene_id"].str.strip().replace({"": pd.NA})
    pc["primary_uniprot"] = (
        pc["uniprot_ids"].fillna("").str.split("|").str[0].str.strip().replace({"": pd.NA})
    )
    return pc[
        [
            "hgnc_id",
            "symbol",
            "entrez_id",
            "ensembl_gene_id",
            "primary_uniprot",
            "uniprot_ids",
            "prev_symbol",
            "alias_symbol",
        ]
    ].reset_index(drop=True)


class CanonicalGeneMapper:
    """Resolve Entrez IDs, UniProt accessions, current symbols, and aliases to HGNC IDs."""

    def __init__(self, hgnc_df: pd.DataFrame) -> None:
        self.hgnc_df = hgnc_df.copy()
        self._by_symbol: dict[str, str] = {}
        self._by_entrez: dict[str, str] = {}
        self._by_uniprot: dict[str, str] = {}
        self._by_prev: dict[str, str] = {}
        self._by_alias: dict[str, str] = {}
        self._hgnc_to_symbol: dict[str, str] = {}

        prev_counts: dict[str, int] = {}
        alias_counts: dict[str, int] = {}

        for hid_val, sym_val, entrez_val, uniprot_val, prev_val, alias_val in zip(
            self.hgnc_df["hgnc_id"].tolist(),
            self.hgnc_df["symbol"].tolist(),
            self.hgnc_df["entrez_id"].tolist(),
            self.hgnc_df["uniprot_ids"].tolist(),
            self.hgnc_df["prev_symbol"].tolist(),
            self.hgnc_df["alias_symbol"].tolist(),
            strict=True,
        ):
            hid = str(hid_val)
            sym = str(sym_val)
            self._hgnc_to_symbol[hid] = sym
            self._by_symbol[sym] = hid

            if pd.notna(entrez_val):
                self._by_entrez[str(entrez_val).strip().split(".")[0]] = hid

            if pd.notna(uniprot_val):
                for acc in str(uniprot_val).split("|"):
                    acc = acc.strip()
                    if acc and acc not in self._by_uniprot:
                        self._by_uniprot[acc] = hid

            if pd.notna(prev_val):
                for prev in str(prev_val).split("|"):
                    prev = prev.strip()
                    if prev:
                        prev_counts[prev] = prev_counts.get(prev, 0) + 1
                        self._by_prev[prev] = hid

            if pd.notna(alias_val):
                for alias in str(alias_val).split("|"):
                    alias = alias.strip()
                    if alias:
                        alias_counts[alias] = alias_counts.get(alias, 0) + 1
                        self._by_alias[alias] = hid

        # Drop ambiguous previous/alias symbols so mappings stay strictly unambiguous
        self._by_prev = {k: v for k, v in self._by_prev.items() if prev_counts.get(k, 0) == 1}
        self._by_alias = {k: v for k, v in self._by_alias.items() if alias_counts.get(k, 0) == 1}

    def resolve(
        self,
        *,
        symbol: str | None = None,
        entrez_id: str | None = None,
        uniprot_id: str | None = None,
    ) -> tuple[str | None, str]:
        """Resolve a gene record to (hgnc_id, match_method) in priority order."""
        if entrez_id is not None and pd.notna(entrez_id):
            key = str(entrez_id).strip().split(".")[0]
            if key in self._by_entrez:
                return self._by_entrez[key], "entrez_id"

        if uniprot_id is not None and pd.notna(uniprot_id):
            key = str(uniprot_id).strip()
            if key in self._by_uniprot:
                return self._by_uniprot[key], "uniprot_id"

        if symbol is not None and pd.notna(symbol):
            key = str(symbol).strip()
            if key in self._by_symbol:
                return self._by_symbol[key], "symbol"
            if key in self._by_prev:
                return self._by_prev[key], "prev_symbol"
            if key in self._by_alias:
                return self._by_alias[key], "alias_symbol"

        return None, "unmatched"

    def canonical_symbol(self, hgnc_id: str | None) -> str | None:
        if hgnc_id is None:
            return None
        return self._hgnc_to_symbol.get(hgnc_id)
