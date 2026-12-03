# darkdep

**Annotation-free protein representations and paralog buffering for cancer gene dependency prediction in the dark proteome.**

`darkdep` is an open-source, fully reproducible Python package for quantifying literature bias ("the streetlight effect") and homology leakage in cancer gene essentiality models, and for predicting pan-cancer and tumor-lineage-specific dependencies for understudied (`Tdark`) and unscreened human protein-coding genes using **zero curated biological networks or pathway annotations**.

---

## Key Findings (Reproduced End-to-End)

All headline numbers below trace directly to `bash scripts/reproduce_all.sh` (19/19 unit & anti-leakage tests passing, DepMap 24Q4 Public, Pharos/TCRD, UniProt UP000005640, STRING v12.0, Sanger Project Score, DEMETER2 RNAi, and gnomAD v4.1):

1. **8.2-fold CRISPR screening blind spot in `Tdark`:** After 1:1 HGNC/Entrez/UniProt reconciliation across 19,300 approved human protein-coding genes, **18.8% of `Tdark` genes are unscreened in DepMap 24Q4**, versus **2.3%** (`Tclin`), **2.3%** (`Tchem`), and **2.8%** (`Tbio`).
2. **Severe streetlight effect in curated PPI models (-0.202 AUROC cliff):** Under a strict 5-fold **MMseqs2 30% sequence-identity homology split** (`selective_only`), curated `string_ppi` drops monotonically from **`Tclin` (0.780) → `Tchem` (0.775) → `Tbio` (0.745) → `Tdark` (0.578)**.
3. **Annotation-free protein + paralog buffering rescues `Tdark`:**
   - **Gene-level selective essentiality (30% homology split):** `esm2_expr_paralog` achieves **0.740 AUROC** on `Tdark` vs. `0.578` for `string_ppi` (**ΔAUROC = +0.162 [95% CI: +0.131, +0.191], $p < 0.0005$; ΔAUPRC = +0.173, $p < 0.0005$**), **+0.070 AUROC** over expression alone ($p < 0.0005$), and **+0.032 AUPRC** ($p = 0.003$) over a non-PLM MMseqs2 sequence-paralog baseline. Pure sequence (`esm2_only`, `0.619`) alone outperforms `string_ppi` on `Tdark` (**ΔAUROC = +0.041, $p = 0.013$**).
   - **Confounder control:** On `Tdark` ($n = 1{,}958$), `log(seq_len) + expr_mean` yields `0.662` AUROC; adding `esm2_expr_paralog` lifts AUROC to **`0.744`** (**+0.081** beyond protein length and expression).
   - **Negative control:** Label-shuffled models score **`0.497–0.542`** across all TDL strata.
4. **Homology leakage audit & PLM scaling saturation:**
   - Standard random 5-fold gene splits leak **36.6%** of test genes across ≥30% homology clusters, inflating `esm2_only` AUROC by up to **+0.048** (`Tclin`) and **+0.034** (`Tdark`).
   - Scaling from **ESM-2 650M → ESM-2 3B** saturates (`0.737` vs. `0.728` on `Tdark` selective essentiality), demonstrating that a single 24 GB GPU captures the full sequence signal.
5. **Lineage-specific generalization across 24 tumor types:**
   - **Gene × 24 lineages (5-fold 30% homology split):** `esm2_pca_expr_paralog` ranks #1 on `Tdark` (**0.862 AUROC**, **0.251 Spearman ρ**), beating `string_only` (**+0.076 AUROC, $p < 0.001$**) and `expr_only` (**+0.063 AUROC, $p < 0.001$**), while adding STRING degrades `Tdark` (`0.852` AUROC, `0.229` ρ).
   - **Double Cold-Start (unseen 30% cluster × unseen tumor lineage):** Holds **`0.863` AUROC** on `Tdark` vs. `0.796` for `expr_only` (**+0.067**).
   - **24-fold Leave-Lineage-Out:** **`0.984 ± 0.010`** AUROC / **`0.790 ± 0.078`** AUPRC on `Tdark` across 24 held-out tumor types.
   - **5-seed ensemble stability:** `0.925` (`Tclin`) / `0.854` (`Tchem`) / `0.840` (`Tbio`) / `0.859` (`Tdark`).
6. **Orthogonal external validation & unscreened `Tdark` discovery:**
   - **Wellcome Sanger Project Score (independent KY CRISPR library):** `esm2_expr_paralog` is #1 on `Tdark` (**0.748 AUROC** vs. `0.674` for `string_ppi`, **+0.074**; pure `esm2_only` = `0.708`).
   - **DEMETER2 Combined RNAi:** All annotation-free models outperform `string_ppi` (`0.536`) on `Tdark` (`0.560–0.580`).
   - **gnomAD v4.1 LOEUF evolutionary constraint (795 never-screened `Tdark` genes):** Top-decile predicted unscreened `Tdark` candidates exhibit significantly stronger purifying selection (**median LOEUF `1.078` vs. `1.423`**, one-sided Mann–Whitney **$p = 7.08 \times 10^{-4}$**), surfacing unscreened microproteins (`C11orf98`, `SMIM26`, `PIGBOS1`, `CEBPZOS`), nuclear-inaccessible mitochondrial genes (`MT-ATP8`), and duplicated/constrained paralogs (`EIF3CL`, `CCZ1B`, `ZNG1E` [pLI = 0.996], `RGPD8` [pLI = 0.9996], `FAM86B1`, `POLR2J3`).

---

## Summary Benchmark Table (`Tdark` Selective Essentiality)

| Evaluation Regime | `string_ppi` / `string_only` | `expr_only` | `expr_seq_paralog` | `esm2_only` | **`esm2_expr_paralog` / Dual-Encoder (Ours)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **DepMap 24Q4 Gene-Level** (30% Homology) | 0.578 | 0.670 | 0.724 | 0.619 | **0.740** |
| **Gene × 24 Lineages** (30% Homology) | 0.786 | 0.799 | — | — | **0.862** |
| **Double Cold-Start** (Unseen Cluster × Tumor) | — | 0.796 | — | — | **0.863** |
| **Sanger Project Score** (External KY CRISPR) | 0.674 | 0.711 | 0.742 | 0.708 | **0.748** |
| **DEMETER2 Combined RNAi** (External shRNA) | 0.536 | 0.563 | **0.580** | 0.563 | 0.560 |

---

## Installation

Requires **Python ≥ 3.11** (and **MMseqs2** for homology clustering).

```bash
git clone https://github.com/ryan-tobin/darkdep.git
cd darkdep

python3 -m venv .venv
source .venv/bin/activate

# Core + dev tools (linting & tests)
pip install -e ".[dev]"

# Optional extras:
# pip install -e ".[gpu]"   # PyTorch, Transformers, Safetensors (for ESM-2 & dual-encoder)
# pip install -e ".[ml]"    # LightGBM, XGBoost, Optuna
```

Verify installation and run all 19 unit & anti-leakage tests:

```bash
darkdep info
ruff check src tests
pytest -v
```

---

## Data Sources (100% Open-Access)

All 13 datasets are pinned in [`configs/data_manifest.yaml`](configs/data_manifest.yaml) and verified with SHA-256 receipts (`data/raw/download_receipt.json`) upon download:

| Resource | Release / Identifier | License |
| :--- | :--- | :--- |
| **DepMap CRISPR & Expression** | DepMap 24Q4 Public (Figshare+ `27993248`) | CC BY 4.0 |
| **Pharos / TCRD TDLs** | Figshare `28633796` (`Tclin`/`Tchem`/`Tbio`/`Tdark`) | CC BY 4.0 |
| **HGNC Complete Set** | Approved human protein-coding gene registry | CC0 1.0 |
| **UniProt Reference Proteome** | UP000005640 (*Homo sapiens*) | CC BY 4.0 |
| **STRING PPI Network** | v12.0 (*Homo sapiens*, combined score ≥ 700) | CC BY 4.0 |
| **Wellcome Sanger Project Score** | KY CRISPR library, Chronos (`27676629`) | CC BY 4.0 |
| **DEMETER2 Combined RNAi** | v6 (`13515395`) | CC BY 4.0 |
| **gnomAD Constraint Metrics** | v4.1 (807,162 exomes/genomes; MANE/canonical LOEUF & pLI) | CC0 1.0 |

---

## Reproducing the Full Pipeline

### 1. Data Ingestion, Canonical Mapping & MMseqs2 Homology Clustering (CPU)

```bash
# Fetch all 13 open-access datasets with SHA-256 provenance receipt
darkdep fetch --manifest configs/data_manifest.yaml --out-dir data/raw

# Build 1:1 canonical HGNC/Pharos/DepMap gene table & canonical proteome FASTA
darkdep build-gene-table --raw-dir data/raw --out-dir data/processed
darkdep build-fasta --raw-dir data/raw --processed-dir data/processed

# Generate 30% & 50% homology clusters and non-PLM MMseqs2 paralog baseline
mkdir -p data/interim/mmseqs_tmp
mmseqs easy-cluster data/processed/canonical_proteins.fasta data/processed/mmseqs_30 data/interim/mmseqs_tmp --min-seq-id 0.30 -c 0.80 --cov-mode 0
mmseqs easy-cluster data/processed/canonical_proteins.fasta data/processed/mmseqs_50 data/interim/mmseqs_tmp --min-seq-id 0.50 -c 0.80 --cov-mode 0
mmseqs easy-search data/processed/canonical_proteins.fasta data/processed/canonical_proteins.fasta data/processed/mmseqs_all_vs_all.tsv data/interim/mmseqs_tmp --min-seq-id 0.20 -e 1e-5 --max-seqs 20 --format-output "query,target,pident,alnlen,qcov,tcov,evalue,bits"
awk -F'\t' '$1 != $2' data/processed/mmseqs_all_vs_all.tsv > data/processed/mmseqs_paralogs.tsv
```

### 2. One-Time GPU Protein Embeddings (ESM-2 650M & Optional 3B)

Extract once and cache to `data/embeddings/` (~15 min on a single 24 GB GPU via `darkdep embed-esm2` or Modal):

```bash
# Local GPU:
darkdep embed-esm2 --fasta data/processed/canonical_proteins.fasta --out-dir data/embeddings --batch-size 16

# Or serverless on Modal (L4 for 650M; A100-40GB for 3B scaling ablation):
modal run scripts/modal_embed_esm2.py --batch-size 16
modal run scripts/modal_embed_esm2_3b.py --batch-size 8
```

### 3. End-to-End Modeling, Sweeps, External Validation & Figures

Once raw files, MMseqs2 clusters, and cached embeddings are in place, reproduce every table and Figures 1–4 in one command:

```bash
bash scripts/reproduce_all.sh
```

Or run individual CLI stages:

```bash
darkdep build-features
darkdep build-lineage-panel
darkdep run-benchmark
darkdep run-rigor-audit
darkdep run-external-validation
darkdep make-figures
```

---

## Repository Layout

```text
darkdep/
├── configs/
│   ├── data_manifest.yaml          # Pinned URLs & licenses for all 13 open datasets
│   └── experiment_default.yaml     # QC, MMseqs2 split, and bootstrap parameters
├── scripts/
│   ├── modal_embed_esm2.py         # One-time ESM-2 650M extraction (Modal L4)
│   ├── modal_embed_esm2_3b.py      # One-time ESM-2 3B scaling extraction (Modal A100-40GB)
│   ├── modal_train_lineage.py      # 5-fold 30%-homology Gene x Lineage dual-encoder CV
│   ├── modal_validation_sweeps.py  # 650M vs 3B, 24-fold LLO, Double Cold-Start, 5-seed ensemble
│   └── reproduce_all.sh            # Single-command full end-to-end reproduction script
├── src/darkdep/
│   ├── cli.py                      # Typer CLI entry point (`darkdep ...`)
│   ├── config.py                   # Pydantic v2 schemas for manifests & configs
│   ├── data/
│   │   ├── fetch.py                # Deterministic fetcher with SHA-256 receipts
│   │   ├── mapping.py              # Unambiguous HGNC / Entrez / UniProt / alias mapper
│   │   ├── annotations.py          # Pharos TDL loader (highest-evidence deduplication)
│   │   ├── depmap.py               # DepMap Chronos QC (n_valid >= 800) & selectivity labels
│   │   ├── sequences.py            # UniProt FASTA parser & 1:1 canonical FASTA builder
│   │   └── lineage_dataset.py      # Long-format (gene x 24 tumor lineages) panel builder
│   ├── features/
│   │   ├── plm.py                  # Sliding-window ESM-2 extractor & safetensors I/O
│   │   ├── paralogs.py             # Embedding-space nearest paralog lookup (strict self-exclusion)
│   │   ├── context.py              # DepMap expression summaries & paralog-buffering features
│   │   └── baselines.py            # Curated STRING v12.0 degree & normalized spectral SVD
│   ├── splits/
│   │   ├── homology.py             # MMseqs2 GroupKFold with zero-cluster-leakage assertions
│   │   └── lineage.py              # Leave-lineage-out & Double Cold-Start splitters
│   ├── models/
│   │   ├── tabular.py              # Fold-isolated sklearn pipelines & negative controls
│   │   └── dual_encoder.py         # PyTorch residual Protein x Lineage Context dual-encoder
│   ├── evaluation/
│   │   ├── metrics.py              # Pharos TDL-stratified AUROC/AUPRC/Spearman + bootstrap CIs
│   │   ├── rigor.py                # Paired (gene-clustered) bootstrap, leakage audit, confounders
│   │   └── external.py             # Sanger Score, DEMETER2 RNAi, gnomAD LOEUF & unscreened triage
│   └── viz/
│       └── figures.py              # Publication-ready 300-DPI PNG + PDF Figures 1-4 & Table 2
└── tests/                          # 19 pytest unit, anti-leakage & reproducibility tests
```

---

## Testing & Anti-Leakage Guarantees

Every statistical claim is guarded by automated tests in `tests/`:
- **Zero homology leakage:** `test_leakage.py` asserts zero MMseqs2 cluster overlap between train and test folds and verifies double cold-start splits exclude both held-out clusters and held-out lineages from training.
- **Zero self-paralog leakage:** `test_leakage.py` and `test_features.py` assert strict self-exclusion in paralog buffering.
- **Fold-only preprocessing:** Scalers, median imputers, and ESM-2 PCA projections are fit strictly inside each training fold.
- **ID & coverage QC integrity:** `test_mapping.py` rejects ambiguous gene aliases; `test_depmap.py` enforces library-coverage QC (`min_valid_cell_lines >= 800`).

---

## License

MIT License — see [`LICENSE`](LICENSE).