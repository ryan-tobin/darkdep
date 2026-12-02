"""Parse UniProt human reference proteome FASTA and map 1:1 to canonical HGNC genes."""

from __future__ import annotations

import gzip
from pathlib import Path

import pandas as pd


def parse_uniprot_accession(header: str) -> str:
    """Extract UniProt accession from a FASTA header like '>sp|Q8N5L8|RP25L_HUMAN ...'."""
    line = header.lstrip(">").strip().split()[0]
    parts = line.split("|")
    if len(parts) >= 2 and parts[0] in {"sp", "tr"}:
        return parts[1].strip()
    return line


def load_uniprot_fasta(path: Path | str) -> dict[str, str]:
    """Load a UniProt FASTA (plain or .gz) into {uniprot_accession: amino_acid_sequence}."""
    p = Path(path)
    opener = gzip.open if p.suffix == ".gz" else Path.open
    seqs: dict[str, str] = {}
    current_acc: str | None = None
    chunks: list[str] = []

    with opener(p, "rt", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_acc is not None:
                    seqs[current_acc] = "".join(chunks)
                current_acc = parse_uniprot_accession(line)
                chunks = []
            else:
                chunks.append(line)
        if current_acc is not None:
            seqs[current_acc] = "".join(chunks)

    return seqs


def match_canonical_sequences(
    canonical_genes: pd.DataFrame,
    uniprot_seqs: dict[str, str],
) -> pd.DataFrame:
    """Match each canonical HGNC gene 1:1 to its UniProt protein sequence."""
    rows: list[dict[str, object]] = []
    for hid_val, sym_val, primary_val, uniprot_val in zip(
        canonical_genes["hgnc_id"].tolist(),
        canonical_genes["symbol"].tolist(),
        canonical_genes["primary_uniprot"].tolist(),
        canonical_genes["uniprot_ids"].tolist(),
        strict=True,
    ):
        matched_acc: str | None = None
        seq: str | None = None

        candidates: list[str] = []
        if pd.notna(primary_val):
            candidates.append(str(primary_val).strip())
        if pd.notna(uniprot_val):
            for acc in str(uniprot_val).split("|"):
                acc = acc.strip()
                if acc and acc not in candidates:
                    candidates.append(acc)

        for acc in candidates:
            if acc in uniprot_seqs:
                matched_acc = acc
                seq = uniprot_seqs[acc]
                break

        rows.append(
            {
                "hgnc_id": str(hid_val),
                "symbol": str(sym_val),
                "matched_uniprot": matched_acc,
                "seq_len": len(seq) if seq is not None else 0,
                "sequence": seq,
            }
        )
    return pd.DataFrame(rows)


def write_hgnc_fasta(seq_df: pd.DataFrame, out_fasta: Path | str) -> int:
    """Write matched sequences to a FASTA keyed by hgnc_id (for MMseqs2 and ESM)."""
    valid = seq_df.dropna(subset=["sequence"]).sort_values("hgnc_id")
    out_path = Path(out_fasta)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as fh:
        for hid_val, sym_val, acc_val, seq_val in zip(
            valid["hgnc_id"].tolist(),
            valid["symbol"].tolist(),
            valid["matched_uniprot"].tolist(),
            valid["sequence"].tolist(),
            strict=True,
        ):
            fh.write(f">{hid_val} {sym_val}|{acc_val}\n")
            seq = str(seq_val)
            for start in range(0, len(seq), 80):
                fh.write(seq[start : start + 80] + "\n")
    return len(valid)
