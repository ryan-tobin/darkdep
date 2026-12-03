"""Extract ESM-2 (3B) embeddings on a Modal A100-40GB GPU for PLM scaling ablation."""

from __future__ import annotations

from pathlib import Path

import modal

app = modal.App("darkdep-esm2-3b")
vol = modal.Volume.from_name("darkdep-embeddings", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.3",
        "transformers>=4.42",
        "safetensors>=0.4",
        "numpy>=1.26",
        "pandas>=2.2",
        "pyarrow>=16.0",
    )
    .add_local_python_source("darkdep")
)

ESM2_3B_MODEL = "facebook/esm2_t36_3B_UR50D"


@app.function(
    gpu="A100-40GB",
    image=image,
    volumes={"/vol": vol},
    timeout=7200,
)
def run_esm2_3b_extraction(batch_size: int = 8) -> str:
    """Extract ESM-2 3B mean & max embeddings with progress logging."""
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    from darkdep.features.plm import chunk_sequence, read_hgnc_fasta, save_embeddings

    fasta_path = Path("/vol/canonical_proteins.fasta")
    records = read_hgnc_fasta(fasta_path)
    records.sort(key=lambda r: len(r[1]))

    dev = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(ESM2_3B_MODEL)
    model = AutoModel.from_pretrained(ESM2_3B_MODEL, dtype=torch.bfloat16)
    model.eval().to(dev)
    hidden_dim = int(model.config.hidden_size)
    print(f"Loaded {ESM2_3B_MODEL} (hidden_dim={hidden_dim}) on {torch.cuda.get_device_name(0)}", flush=True)

    flat_chunks: list[str] = []
    chunk_owner: list[int] = []
    n_chunks_per_gene: list[int] = []
    for idx, (_, seq) in enumerate(records):
        windows = chunk_sequence(seq, window_size=1022, stride=512)
        n_chunks_per_gene.append(len(windows))
        for w in windows:
            flat_chunks.append(w)
            chunk_owner.append(idx)

    n_genes = len(records)
    sum_emb = np.zeros((n_genes, hidden_dim), dtype=np.float64)
    total_tokens = np.zeros(n_genes, dtype=np.int64)
    max_emb = np.full((n_genes, hidden_dim), -np.inf, dtype=np.float32)

    total_batches = (len(flat_chunks) + batch_size - 1) // batch_size
    with torch.inference_mode():
        for b_idx, start in enumerate(range(0, len(flat_chunks), batch_size), start=1):
            batch_seqs = flat_chunks[start : start + batch_size]
            batch_owners = chunk_owner[start : start + batch_size]

            encoded = tokenizer(
                batch_seqs,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1024,
            )
            input_ids = encoded["input_ids"].to(dev)
            attention_mask = encoded["attention_mask"].to(dev)

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                reps = outputs.last_hidden_state.float()

            reps_np = reps.cpu().numpy()
            mask_np = attention_mask.cpu().numpy()
            for i, owner in enumerate(batch_owners):
                valid_len = int(mask_np[i].sum())
                res_reps = reps_np[i, 1 : valid_len - 1, :]
                if res_reps.shape[0] == 0:
                    continue
                sum_emb[owner] += res_reps.sum(axis=0, dtype=np.float64)
                total_tokens[owner] += res_reps.shape[0]
                max_emb[owner] = np.maximum(max_emb[owner], res_reps.max(axis=0))

            if b_idx % 200 == 0 or b_idx == total_batches:
                print(f"  Batch {b_idx}/{total_batches} ({100.0 * b_idx / total_batches:.1f}%)", flush=True)

    mean_emb = np.divide(sum_emb, np.maximum(total_tokens[:, None], 1)).astype(np.float32)
    max_emb = np.where(np.isfinite(max_emb), max_emb, 0.0).astype(np.float32)

    hgnc_ids = [r[0] for r in records]
    seq_lens = [len(r[1]) for r in records]
    order = np.argsort(hgnc_ids)

    tensors_path, index_path = save_embeddings(
        Path("/vol"),
        "esm2_3b",
        hgnc_ids=[hgnc_ids[i] for i in order],
        seq_lens=[seq_lens[i] for i in order],
        n_chunks=[n_chunks_per_gene[i] for i in order],
        mean_embeddings=mean_emb[order],
        max_embeddings=max_emb[order],
        model_id=ESM2_3B_MODEL,
    )
    vol.commit()
    return f"Done! Saved {tensors_path.name} and {index_path.name} to Modal volume."


@app.local_entrypoint()
def main(batch_size: int = 8) -> None:
    print(run_esm2_3b_extraction.remote(batch_size=batch_size))