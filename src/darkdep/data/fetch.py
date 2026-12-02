"""Deterministic open-data fetcher with SHA-256 verification and provenance receipts."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import TypedDict

import requests

from darkdep.config import DataManifest, DataSourceSpec


class FetchReceipt(TypedDict):
    """Provenance receipt returned by :func:`fetch_manifest`."""

    manifest_version: str
    fetched_at_utc: str
    files: list[dict[str, object]]


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """

    Args:
        path (Path): _description_
        chunk_size (int, optional): _description_. Defaults to 1<<20.

    Returns:
        str: _description_
    """
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
        return digest.hexdigest()


def fetch_source(
    name: str,
    spec: DataSourceSpec,
    out_dir: Path,
    *,
    force: bool = False,
    timeout: int = 120,
) -> dict[str, object]:
    """Download a single data source and verify its SHA-256 checksum if pinned."""
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / spec.filename

    if target.exists() and not force:
        observed = sha256_file(target)
        if spec.sha256 is None or observed == spec.sha256:
            return {
                "name": name,
                "filename": spec.filename,
                "url": spec.url,
                "release": spec.release,
                "license": spec.license,
                "bytes": target.stat().st_size,
                "sha256": observed,
                "status": "cached",
            }

    tmp_path = target.with_suffix(target.suffix + ".part")
    with requests.get(spec.url, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        with tmp_path.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                if chunk:
                    fh.write(chunk)

    observed = sha256_file(tmp_path)
    if spec.sha256 is not None and observed != spec.sha256:
        tmp_path.unlink(missing_ok=True)
        raise ValueError(
            f"SHA-256 mismatch for {name} ({spec.filename}): "
            f"expected {spec.sha256}, observed {observed}"
        )

    tmp_path.replace(target)
    return {
        "name": name,
        "filename": spec.filename,
        "url": spec.url,
        "release": spec.release,
        "license": spec.license,
        "bytes": target.stat().st_size,
        "sha256": observed,
        "status": "downloaded",
    }


def fetch_manifest(
    manifest: DataManifest,
    out_dir: Path,
    *,
    sources: list[str] | None = None,
    force: bool = False,
) -> FetchReceipt:
    """Download all (or selected) sources in a manifest and write a provenance receipt."""
    selected = sources or list(manifest.sources.keys())
    records: list[dict[str, object]] = []
    for name in selected:
        if name not in manifest.sources:
            raise KeyError(f"Unknown source '{name}'. Available: {list(manifest.sources.keys())}")
        records.append(fetch_source(name, manifest.sources[name], out_dir, force=force))

    receipt: FetchReceipt = {
        "manifest_version": manifest.version,
        "fetched_at_utc": datetime.now(UTC).isoformat(),
        "files": records,
    }
    receipt_path = out_dir / "download_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt
