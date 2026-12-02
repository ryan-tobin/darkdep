"""CPU unit tests for PLM sequence chunking and safetensors persistence."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from darkdep.features.plm import chunk_sequence, read_hgnc_fasta, save_embeddings


def test_chunk_sequence_short_and_long() -> None:
    assert chunk_sequence("MAAAAK", window_size=10, stride=5) == ["MAAAAK"]

    seq = "A" * 12
    chunks = chunk_sequence(seq, window_size=6, stride=4)
    assert chunks == ["A" * 6, "A" * 6, "A" * 4]
    assert len(chunks[0]) == 6
    assert chunks[-1] == seq[8:12]


def test_read_hgnc_fasta_and_save_embeddings(tmp_path: Path) -> None:
    safetensors_np = pytest.importorskip("safetensors.numpy")

    fasta = tmp_path / "test.fasta"
    fasta.write_text(
        ">HGNC:1 RPP25L|Q8N5L8\nMAAAAK\n>HGNC:2 TADA1|Q96BN2\nMSSSSV\n", encoding="utf-8"
    )
    recs = read_hgnc_fasta(fasta)
    assert recs == [("HGNC:1", "MAAAAK"), ("HGNC:2", "MSSSSV")]

    mean_emb = np.ones((2, 8), dtype=np.float32)
    max_emb = np.full((2, 8), 2.0, dtype=np.float32)
    t_path, i_path = save_embeddings(
        tmp_path,
        "esm2_test",
        hgnc_ids=["HGNC:1", "HGNC:2"],
        seq_lens=[6, 6],
        n_chunks=[1, 1],
        mean_embeddings=mean_emb,
        max_embeddings=max_emb,
        model_id="test-model",
    )

    loaded = safetensors_np.load_file(str(t_path))
    np.testing.assert_allclose(loaded["mean"], mean_emb)
    np.testing.assert_allclose(loaded["max"], max_emb)

    idx_df = pd.read_parquet(i_path)
    assert list(idx_df["hgnc_id"]) == ["HGNC:1", "HGNC:2"]
