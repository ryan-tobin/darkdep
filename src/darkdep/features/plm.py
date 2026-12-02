"""GPU protein language model embedding extraction (ESM-2) with sliding-window chunking."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_ESM2_MODEL = "facebook/esm2_t33_650M_UR50D"


def chunk_sequence(seq: str, *, window_size: int = 1022, stride: int = 512) -> list[str]:
    """Split long protein sequences into overlapping windows so C-terminal domains are not lost."""
    if window_size < 1 or stride < 1 or stride > window_size:
        raise ValueError("Require 1 <= stride <= window_size.")
    if len(seq) <= window_size:
        return [seq]

    chunks: list[str] = []
    start = 0
    while start < len(seq):
        end = min(start + window_size, len(seq))
        chunks.append(seq[start:end])
        if end == len(seq):
            break
        start += stride
    return chunks


def read_hgnc_fasta(fasta_path: Path | str) -> list[tuple[str, str]]:
    """Read canonical_proteins.fasta into a list of (hgnc_id, sequence) tuples."""
    records: list[tuple[str, str]] = []
    current_id: str | None = None
    chunks: list[str] = []

    with Path(fasta_path).open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_id is not None:
                    records.append((current_id, "".join(chunks)))
                current_id = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line)
        if current_id is not None:
            records.append((current_id, "".join(chunks)))
    return records


def save_embeddings(
    out_dir: Path | str,
    stem: str,
    *,
    hgnc_ids: list[str],
    seq_lens: list[int],
    n_chunks: list[int],
    mean_embeddings: np.ndarray,
    max_embeddings: np.ndarray,
    model_id: str,
) -> tuple[Path, Path]:
    """Save float32 mean/max embeddings to .safetensors and row metadata to .parquet."""
    from safetensors.numpy import save_file

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    tensors_path = out_path / f"{stem}.safetensors"
    index_path = out_path / f"{stem}_index.parquet"

    save_file(
        {
            "mean": np.asarray(mean_embeddings, dtype=np.float32),
            "max": np.asarray(max_embeddings, dtype=np.float32),
        },
        str(tensors_path),
    )

    index_df = pd.DataFrame(
        {
            "row_idx": np.arange(len(hgnc_ids), dtype=int),
            "hgnc_id": hgnc_ids,
            "seq_len": seq_lens,
            "n_chunks": n_chunks,
            "model_id": model_id,
        }
    )
    index_df.to_parquet(index_path, index=False)
    return tensors_path, index_path


def extract_esm2_embeddings(
    fasta_path: Path | str,
    out_dir: Path | str,
    *,
    model_id: str = DEFAULT_ESM2_MODEL,
    stem: str = "esm2_650m",
    batch_size: int = 8,
    window_size: int = 1022,
    stride: int = 512,
    device: str | None = None,
) -> tuple[Path, Path]:
    """Extract length-sorted, sliding-window ESM-2 mean and max embeddings on GPU."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    records = read_hgnc_fasta(fasta_path)
    # Sort by sequence length to minimize padding waste during batching
    records.sort(key=lambda r: len(r[1]))

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = dev.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id)
    model.eval().to(dev)
    hidden_dim = int(model.config.hidden_size)

    # Flatten all protein chunks while tracking parent protein index
    flat_chunks: list[str] = []
    chunk_owner: list[int] = []
    n_chunks_per_gene: list[int] = []

    for idx, (_, seq) in enumerate(records):
        windows = chunk_sequence(seq, window_size=window_size, stride=stride)
        n_chunks_per_gene.append(len(windows))
        for w in windows:
            flat_chunks.append(w)
            chunk_owner.append(idx)

    n_genes = len(records)
    sum_emb = np.zeros((n_genes, hidden_dim), dtype=np.float64)
    total_tokens = np.zeros(n_genes, dtype=np.int64)
    max_emb = np.full((n_genes, hidden_dim), -np.inf, dtype=np.float32)

    with torch.inference_mode():
        for start in range(0, len(flat_chunks), batch_size):
            batch_seqs = flat_chunks[start : start + batch_size]
            batch_owners = chunk_owner[start : start + batch_size]

            encoded = tokenizer(
                batch_seqs,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=window_size + 2,
            )
            input_ids = encoded["input_ids"].to(dev)
            attention_mask = encoded["attention_mask"].to(dev)

            with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                reps = outputs.last_hidden_state.float()

            reps_np = reps.cpu().numpy()
            mask_np = attention_mask.cpu().numpy()

            for i, owner in enumerate(batch_owners):
                # Strip BOS (index 0) and EOS (last non-pad token)
                valid_len = int(mask_np[i].sum())
                res_reps = reps_np[i, 1 : valid_len - 1, :]
                if res_reps.shape[0] == 0:
                    continue
                sum_emb[owner] += res_reps.sum(axis=0, dtype=np.float64)
                total_tokens[owner] += res_reps.shape[0]
                max_emb[owner] = np.maximum(max_emb[owner], res_reps.max(axis=0))

    mean_emb = np.divide(
        sum_emb,
        np.maximum(total_tokens[:, None], 1),
    ).astype(np.float32)
    max_emb = np.where(np.isfinite(max_emb), max_emb, 0.0).astype(np.float32)

    # Restore deterministic HGNC ID ordering before saving
    hgnc_ids = [r[0] for r in records]
    seq_lens = [len(r[1]) for r in records]
    order = np.argsort(hgnc_ids)

    return save_embeddings(
        out_dir,
        stem,
        hgnc_ids=[hgnc_ids[i] for i in order],
        seq_lens=[seq_lens[i] for i in order],
        n_chunks=[n_chunks_per_gene[i] for i in order],
        mean_embeddings=mean_emb[order],
        max_embeddings=max_emb[order],
        model_id=model_id,
    )
