"""Run one-time ESM-2 (650M) embedding extraction on a Modal L4 GPU."""

from __future__ import annotations

from pathlib import Path

import modal

app = modal.App("darkdep-esm2")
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


@app.function(
    gpu="L4",
    image=image,
    volumes={"/vol": vol},
    timeout=3600,
)
def run_esm2_extraction(batch_size: int = 16) -> str:
    """Extract ESM-2 650M embeddings from /vol/canonical_proteins.fasta onto /vol."""
    from darkdep.features.plm import DEFAULT_ESM2_MODEL, extract_esm2_embeddings

    fasta_path = Path("/vol/canonical_proteins.fasta")
    out_dir = Path("/vol")

    print(
        f"Starting {DEFAULT_ESM2_MODEL} extraction from {fasta_path} (batch_size={batch_size})..."
    )
    tensors_path, index_path = extract_esm2_embeddings(
        fasta_path=fasta_path,
        out_dir=out_dir,
        model_id=DEFAULT_ESM2_MODEL,
        stem="esm2_650m",
        batch_size=batch_size,
    )
    vol.commit()
    msg = f"Done! Saved {tensors_path.name} and {index_path.name} to Modal volume."
    print(msg)
    return msg


@app.local_entrypoint()
def main(batch_size: int = 16) -> None:
    print(run_esm2_extraction.remote(batch_size=batch_size))
