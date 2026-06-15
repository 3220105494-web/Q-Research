"""Data catalog — registry of adapters and datasets."""

import json
import logging
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from qresearch.data.exceptions import AdapterNotFoundError
from qresearch.data.manifest import DatasetManifest, build_manifest
from qresearch.data.normalization import normalize_to_canonical
from qresearch.data.quality import run_all_checks
from qresearch.data.schemas import CANONICAL_COLUMNS
from qresearch.data.storage import (
    write_manifest as storage_write_manifest,
)
from qresearch.data.storage import (
    write_normalized,
    write_quality_report,
)

logger = logging.getLogger(__name__)

DATA_ROOT = Path("data")


@dataclass
class IngestRequest:
    source: str
    market: str = "CN"
    frequency: str = "1d"
    start: date | None = None
    end: date | None = None
    instruments: list[str] = field(default_factory=list)
    path: Path | None = None
    encoding: str = "utf-8"
    price_adjustment: str = "raw"
    column_mapping: dict = field(default_factory=dict)
    synthetic_config: dict = field(default_factory=dict)


class DataCatalog:
    """Registry of data adapters and ingested datasets."""

    def __init__(self):
        self._adapters: dict[str, object] = {}

    def register(self, name: str, adapter: object) -> None:
        self._adapters[name] = adapter

    def get(self, name: str) -> object:
        if name not in self._adapters:
            raise AdapterNotFoundError(f"No adapter registered for '{name}'")
        return self._adapters[name]

    def list_sources(self) -> list[str]:
        return sorted(self._adapters.keys())

    def ingest(self, request: IngestRequest) -> DatasetManifest:
        """Run full ingestion pipeline: raw → normalize → validate → store."""
        adapter = self.get(request.source)

        # 1. Load raw
        raw = adapter.load_raw(request)

        # 2. Save raw snapshot
        raw_dir = DATA_ROOT / "raw" / f"source={request.source}"
        raw_dir.mkdir(parents=True, exist_ok=True)
        raw_path = raw_dir / f"{_make_id(request)}_raw.parquet"
        raw.to_parquet(raw_path)

        # 3. Normalize
        normalized = normalize_to_canonical(
            raw, market=request.market, frequency=request.frequency,
            source=request.source, source_adjustment=request.price_adjustment,
        )

        # 4. Quality check
        quality = run_all_checks(normalized, CANONICAL_COLUMNS)
        if not quality.passes:
            write_quality_report(quality)
            logger.warning("Quality check failed: %d blocking, %d errors",
                           quality.blocking_count, quality.error_count)

        # 5. Store normalized
        ds_id = _make_id(request)
        year = request.start.year if request.start else 2024
        norm_path = write_normalized(normalized, request.market, request.frequency, year, ds_id)

        # 6. Build manifest
        manifest = build_manifest(
            df=normalized, dataset_id=ds_id,
            source=request.source, market=request.market,
            frequency=request.frequency, price_adjustment=request.price_adjustment,
            quality_report=quality,
            raw_paths=[str(raw_path)], normalized_paths=[str(norm_path)],
            query_params={"start": str(request.start), "end": str(request.end)},
            synthetic="synthetic" in request.source,
        )
        storage_write_manifest(manifest)
        write_quality_report(quality)

        return manifest

    def validate(self, dataset_id: str) -> dict:
        """Return quality report for an existing dataset."""
        report_path = DATA_ROOT / "quality_reports" / f"{dataset_id}.json"
        if report_path.exists():
            with open(report_path, encoding="utf-8") as f:
                return json.load(f)
        raise FileNotFoundError(f"No quality report for '{dataset_id}'")


def _make_id(request: IngestRequest) -> str:
    """Generate a unique dataset ID from request parameters."""
    import hashlib
    parts = f"{request.market}_{request.frequency}_{request.source}_{request.start}_{request.end}"
    h = hashlib.sha256(parts.encode()).hexdigest()[:8]
    return f"{request.market.lower()}_{request.frequency}_{request.source}_{request.start}_{request.end}_{h}"
