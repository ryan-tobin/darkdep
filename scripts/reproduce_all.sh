#!/usr/bin/env bash
set -euo pipefail

echo "=== darkdep Full Reproduction Run ($(git rev-parse --short HEAD)) ==="
pytest -v

# 1. Verify cached raw downloads + rebuild processed tables
darkdep fetch --manifest configs/data_manifest.yaml --out-dir data/raw
darkdep build-gene-table --raw-dir data/raw --out-dir data/processed
darkdep build-fasta --raw-dir data/raw --processed-dir data/processed
darkdep build-features --raw-dir data/raw --processed-dir data/processed --embeddings-dir data/embeddings
darkdep build-lineage-panel --raw-dir data/raw --processed-dir data/processed

# 2. Phase 3: 5-fold 30%-homology benchmark
darkdep run-benchmark \
    --processed-dir data/processed \
    --embeddings-dir data/embeddings \
    --results-dir results/phase3_benchmark \
    --clusters-file mmseqs_30_cluster.tsv

# 3. Phase 4: GPU lineage ablation & validation sweeps (Modal)
modal run scripts/modal_train_lineage.py --epochs 12 --batch-size 2048 --pca-dim 64
modal run scripts/modal_validation_sweeps.py --epochs 10 --batch-size 4096 --pca-dim 64

mkdir -p results/phase4_lineage results/phase4_sweeps
modal volume get --force darkdep-embeddings /results/phase4_lineage/lineage_tdl_metrics.csv results/phase4_lineage/
modal volume get --force darkdep-embeddings /results/phase4_lineage/within_gene_lineage_rho.csv results/phase4_lineage/
modal volume get --force darkdep-embeddings /results/phase4_lineage/lineage_oof.parquet results/phase4_lineage/
modal volume get --force darkdep-embeddings /results/phase4_sweeps/plm_scaling_650m_vs_3b.csv results/phase4_sweeps/
modal volume get --force darkdep-embeddings /results/phase4_sweeps/leave_lineage_out_24fold.csv results/phase4_sweeps/
modal volume get --force darkdep-embeddings /results/phase4_sweeps/double_cold_start_metrics.csv results/phase4_sweeps/
modal volume get --force darkdep-embeddings /results/phase4_sweeps/multiseed_stability.csv results/phase4_sweeps/

# 4. Phase 4.2 rigor audit, Phase 5 external validation, Phase 6 figures
darkdep run-rigor-audit
darkdep run-external-validation
darkdep make-figures

echo "=== Reproduction complete! Figures saved to results/figures/ ==="