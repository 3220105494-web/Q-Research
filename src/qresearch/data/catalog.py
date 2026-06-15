"""Data catalog — registry of adapters and datasets."""

import json
import logging
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from qresearch.data.exceptions import AdapterNotFoundError
from qresearch.data.hashing import hash_dataframe
from qresearch.data.manifest import DatasetManifest, build_manifest
from qresearch.data.normalization import normalize_to_canonical
from qresearch.data.quality import run_all_checks
from qresearch.data.schemas import CANONICAL_COLUMNS, PRIMARY_KEY
from qresearch.data.storage import write_manifest as storage_write_manifest
from qresearch.data.storage import write_normalized, write_quality_report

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
        raw_path = raw_dir / f"{_make_query_id(request)}_raw.parquet"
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

        # 5. Compute content hash BEFORE storing (so we have it for ID)
        content_hash = hash_dataframe(normalized, sort_keys=PRIMARY_KEY)

        # 6. Store normalized (idempotent: skip if same content hash exists)
        ds_id = _make_dataset_id(request, content_hash)
        existing = self._get_existing_manifest(ds_id)
        if existing and existing.get("dataset_hash") == content_hash:
            logger.info("Dataset %s already exists (hash match) — skipping write", ds_id)
            return DatasetManifest(**existing)

        year = request.start.year if request.start else 2024
        norm_path = write_normalized(normalized, request.market, request.frequency, year, ds_id)

        # 7. Build manifest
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

    def _get_existing_manifest(self, dataset_id: str):
        """Check if a manifest already exists for this ID."""
        p = DATA_ROOT / "manifests" / f"{dataset_id}.json"
        if p.exists():
            import json
            with open(p, encoding="utf-8") as f:
                return json.load(f)
        return None

    def validate(self, dataset_id: str) -> dict:
        """Return quality report for an existing dataset."""
        report_path = DATA_ROOT / "quality_reports" / f"{dataset_id}.json"
        if report_path.exists():
            with open(report_path, encoding="utf-8") as f:
                return json.load(f)
        raise FileNotFoundError(f"No quality report for '{dataset_id}'")


def _make_query_id(request: IngestRequest) -> str:
    """Generate a query-based ID from request parameters (not content)."""
    import hashlib
    parts = f"{request.market}_{request.frequency}_{request.source}_{request.start}_{request.end}"
    h = hashlib.sha256(parts.encode()).hexdigest()[:8]
    return f"{request.market.lower()}_{request.frequency}_{request.source}_{request.start}_{request.end}_{h}"


def _make_dataset_id(request: IngestRequest, content_hash: str) -> str:
    """Generate dataset ID from query params + content hash.

    Format: {market}_{freq}_{source}_{start}_{end}_{content_hash[:8]}
    """
    return (
        f"{request.market.lower()}_{request.frequency}_{request.source}"
        f"_{request.start}_{request.end}_{content_hash[:8]}"
    )
