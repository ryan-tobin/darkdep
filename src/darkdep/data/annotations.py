"""Pharos Target Development Level (TDL) and study-bias annotation loader."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from darkdep.data.mapping import CanonicalGeneMapper

TDL_RANK: dict[str, int] = {"Tclin": 0, "Tchem": 1, "Tbio": 2, "Tdark": 3}


def load_pharos_tdls(path: Path | str, mapper: CanonicalGeneMapper | None = None) -> pd.DataFrame:
    """Load Pharos TDL annotations and optionally map to canonical HGNC Ids.

    When duplicate targets map to the same gene, retains the highest-evidence TDL
    (Tclin > Tchem > Tbio > Tdark) so no well-studied gene is mislabeled as Tdark.
    """
    df = pd.read_csv(path)
    rename_map = {
        "UniProt": "pharos_uniprot",
        "Symbol": "pharos_symbol",
        "Name": "pharos_name",
        "Target Development Level": "tdl",
        "IDG Family": "idg_family",
        "Novelty": "pharos_novelty",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
    df["_tdl_rank"] = df["tdl"].map(TDL_RANK).fillna(9)

    if mapper is not None:
        resolved = {
            mapper.resolve(symbol=sym, uniprot_id=uni)
            for sym, uni in zip(df["pharos_symbol"], df["pharos_uniprot"], strict=False)
        }
        df["hgnc_id"] = [r[0] for r in resolved]
        df["pharos_match_method"] = [r[1] for r in resolved]
        dedup_key = "hgnc_id"
        df = df.dropna(subset=[dedup_key])
    else:
        dedup_key = "pharos_symbol"
        df = df.dropna(subset=[dedup_key])

    out = (
        df.sort_values("_tdl_rank", kind="mergesort")
        .drop_duplicates(subset=[dedup_key], keep="first")
        .drop(columns=["_tdl_rank"])
        .reset_index(drop=True)
    )
    return out
