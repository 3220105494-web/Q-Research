"""Dataset manifest — metadata and versioning for each dataset."""

from datetime import datetime
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, Field

from qresearch.data.hashing import hash_dataframe
from qresearch.data.quality import DataQualityReport
from qresearch.data.schemas import CURRENT_SCHEMA_VERSION, PRIMARY_KEY


class DatasetManifest(BaseModel):
    dataset_id: str
    schema_version: str = CURRENT_SCHEMA_VERSION
    source: str
    source_version: str | None = None
    market: str
    frequency: str
    price_adjustment: str
    requested_instruments: list[str] = Field(default_factory=list)
    actual_instruments: list[str] = Field(default_factory=list)
    start_date: str
    end_date: str
    row_count: int
    instrument_count: int
    trading_date_count: int
    raw_snapshot_paths: list[str] = Field(default_factory=list)
    normalized_paths: list[str] = Field(default_factory=list)
    file_hashes: dict[str, str] = Field(default_factory=dict)
    dataset_hash: str = ""
    query_parameters: dict = Field(default_factory=dict)
    quality_summary: dict = Field(default_factory=dict)
    manifest_hash: str = ""
    availability_assumption: str = "available after session close"
    synthetic: bool = False
    created_at: datetime = Field(default_factory=datetime.now)


def build_manifest(
    df: pd.DataFrame,
    dataset_id: str,
    source: str,
    market: str,
    frequency: str,
    price_adjustment: str,
    quality_report: DataQualityReport,
    raw_paths: list[str],
    normalized_paths: list[str],
    query_params: dict,
    synthetic: bool = False,
    source_version: str | None = None,
) -> DatasetManifest:
    """Build a manifest from normalized data and quality report."""

    # Compute dataset hash from content
    content_hash = hash_dataframe(df, sort_keys=PRIMARY_KEY)

    # Compute file hashes
    file_hashes = {}
    for p in normalized_paths:
        try:
            from qresearch.data.hashing import hash_file
            file_hashes[p] = hash_file(Path(p))
        except Exception:
            pass

    instruments = sorted(df["instrument"].unique().tolist()) if "instrument" in df.columns else []

    # Compute manifest hash from stable fields (excludes created_at, absolute paths)
    from qresearch.data.hashing import hash_strings
    rcount = len(df)
    manifest_hash = hash_strings(
        dataset_id, str(source), str(source_version or ""), market, frequency,
        price_adjustment, str(rcount), str(len(instruments)),
        content_hash,
    )

    return DatasetManifest(
        dataset_id=dataset_id,
        source=source,
        source_version=source_version,
        market=market,
        frequency=frequency,
        price_adjustment=price_adjustment,
        actual_instruments=instruments,
        start_date=str(df["datetime"].min())[:10] if "datetime" in df.columns else "",
        end_date=str(df["datetime"].max())[:10] if "datetime" in df.columns else "",
        row_count=len(df),
        instrument_count=len(instruments),
        trading_date_count=df["datetime"].nunique() if "datetime" in df.columns else 0,
        raw_snapshot_paths=raw_paths,
        normalized_paths=normalized_paths,
        file_hashes=file_hashes,
        dataset_hash=content_hash,
        manifest_hash=manifest_hash,
        query_parameters=query_params,
        quality_summary={
            "passes": quality_report.passes,
            "blocking": quality_report.blocking_count,
            "errors": quality_report.error_count,
            "warnings": quality_report.warning_count,
        },
        synthetic=synthetic,
    )
