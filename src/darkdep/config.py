"""Pydantic configuration models and YAML loaders for darkdep."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class DataSourceSpec(BaseModel):
    """Specification for a single open-access downloadable dataset."""

    filename: str
    url: str
    release: str
    license: str
    sha256: str | None = None


class DataManifest(BaseModel):
    """Collection of pinned open-access data sources."""

    version: str
    description: str
    sources: dict[str, DataSourceSpec]


class DepMapQCConfig(BaseModel):
    """Thresholds for DepMap CRISPR quality control and selectivity labels."""

    dependency_prob_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    pan_essential_fraction: float = Field(default=0.90, ge=0.0, le=1.0)
    selective_min_cell_lines: int = Field(default=10, ge=1)
    min_valid_cell_lines: int = Field(default=800, ge=1)
    min_lineage_cell_lines: int = Field(default=10, ge=1)
    lineage_enriched_min_frac: float = Field(default=0.20, ge=0.0, le=1.0)
    lineage_enriched_min_delta_frac: float = Field(default=0.15, ge=0.0, le=1.0)
    lineage_enriched_max_delta_eff: float = Field(default=-0.15, le=0.0)


class SplitConfig(BaseModel):
    """Parameters for leakage-free homology and lineage splits."""

    homology_identity_threshold: float = Field(default=0.30, gt=0.0, le=1.0)
    n_folds: int = Field(default=5, ge=2)


class EvaluationConfig(BaseModel):
    """Parameters for TDL-stratified evaluation and uncertainty estimation."""

    n_bootstrap: int = Field(default=1000, ge=10)
    ci_alpha: float = Field(default=0.05, gt=0.0, lt=1.0)
    tdl_order: list[str] = Field(default_factory=lambda: ["Tclin", "Tchem", "Tbio", "Tdark"])


class ExperimentConfig(BaseModel):
    """Top-level experiment configuration."""

    seed: int = 42
    depmap: DepMapQCConfig = Field(default_factory=DepMapQCConfig)
    splits: SplitConfig = Field(default_factory=SplitConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)


def load_manifest(path: Path | str) -> DataManifest:
    """Load and validate a data manifest YAML file."""
    with Path(path).open("r", encoding="utf-8") as fh:
        raw: object = yaml.safe_load(fh)
    return DataManifest.model_validate(raw)


def load_experiment_config(path: Path | str) -> ExperimentConfig:
    """Load and validate an experiment configuration YAML file."""
    with Path(path).open("r", encoding="utf-8") as fh:
        raw: object = yaml.safe_load(fh)
    return ExperimentConfig.model_validate(raw)