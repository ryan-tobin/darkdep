"""Tests for Pydantic config and YAML manifest loading."""

from pathlib import Path

from darkdep.config import load_experiment_config, load_manifest

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_load_default_manifest() -> None:
    manifest = load_manifest(REPO_ROOT / "configs/data_manifest.yaml")
    assert manifest.version == "1.0"
    assert "pharos_tdls" in manifest.sources
    assert "hgnc_complete_set" in manifest.sources
    assert "depmap_crispr_dependency" in manifest.sources


def test_load_default_experiment_config() -> None:
    cfg = load_experiment_config(REPO_ROOT / "configs/experiment_default.yaml")
    assert cfg.seed == 42
    assert cfg.depmap.min_valid_cell_lines == 800
    assert cfg.splits.homology_identity_threshold == 0.30
    assert cfg.evaluation.tdl_order == ["Tclin", "Tchem", "Tbio", "Tdark"]