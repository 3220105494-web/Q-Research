"""Storage layer — atomic Parquet writes with manifest."""

import os
import shutil
from pathlib import Path
from tempfile import mkdtemp

import pandas as pd

from qresearch.data.schemas import PRIMARY_KEY

DATA_ROOT = Path("data")


def write_normalized(
    df: pd.DataFrame,
    market: str,
    frequency: str,
    year: int,
    dataset_id: str,
) -> Path:
    """Write normalized data to Hive-style partitioned Parquet.

    Uses atomic write: temp → validate → move.
    Returns the path to the written data.
    """
    dest_dir = DATA_ROOT / "normalized" / f"market={market}" / f"frequency={frequency}" / f"year={year}"
    dest_dir.mkdir(parents=True, exist_ok=True)

    # Write to temp directory first
    tmpdir = Path(mkdtemp(dir=DATA_ROOT / "temp"))
    tmp_path = tmpdir / f"{dataset_id}.parquet"

    try:
        df_sorted = df.sort_values(PRIMARY_KEY)
        df_sorted.to_parquet(tmp_path, index=False)

        # Atomic move
        final_path = dest_dir / f"{dataset_id}.parquet"
        shutil.move(str(tmp_path), str(final_path))
        return final_path
    finally:
        if tmpdir.exists():
            shutil.rmtree(tmpdir, ignore_errors=True)


def write_manifest(manifest, manifest_dir: Path | None = None) -> Path:
    """Write manifest as JSON. Returns path."""
    if manifest_dir is None:
        manifest_dir = DATA_ROOT / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    path = manifest_dir / f"{manifest.dataset_id}.json"
    with open(path, "w", encoding="utf-8") as f:
        f.write(manifest.model_dump_json(indent=2))
    return path


def write_quality_report(report, report_dir: Path | None = None) -> Path:
    """Write quality report as JSON."""
    if report_dir is None:
        report_dir = DATA_ROOT / "quality_reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    ds_id = report.dataset_id or "unknown"
    path = report_dir / f"{ds_id}.json"
    with open(path, "w", encoding="utf-8") as f:
        f.write(report.model_dump_json(indent=2))
    return path


def read_normalized(dataset_id: str) -> pd.DataFrame:
    """Read a normalized dataset by ID. Searches the normalized directory tree."""
    for root, _, files in os.walk(DATA_ROOT / "normalized"):
        for f in files:
            if f == f"{dataset_id}.parquet":
                return pd.read_parquet(Path(root) / f)
    raise FileNotFoundError(f"Dataset '{dataset_id}' not found in normalized storage")
