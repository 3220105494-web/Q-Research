"""Tests for storage layer."""
import shutil
from datetime import date
from pathlib import Path

from qresearch.data.adapters.synthetic import SyntheticDataAdapter
from qresearch.data.catalog import IngestRequest
from qresearch.data.manifest import build_manifest
from qresearch.data.normalization import normalize_to_canonical
from qresearch.data.quality import run_all_checks
from qresearch.data.schemas import CANONICAL_COLUMNS
from qresearch.data.storage import (
    read_normalized,
    write_manifest,
    write_normalized,
)


class TestStorage:
    def setup_method(self):
        self.tmp = Path("data/temp/test_storage")
        self.tmp.mkdir(parents=True, exist_ok=True)

    def teardown_method(self):
        if self.tmp.exists():
            shutil.rmtree(self.tmp, ignore_errors=True)
        norm = Path("data/normalized/market=CN/frequency=1d/year=2023")
        if norm.exists():
            shutil.rmtree(Path("data/normalized"), ignore_errors=True)
        for d in ["data/manifests", "data/quality_reports"]:
            if Path(d).exists():
                shutil.rmtree(Path(d), ignore_errors=True)

    def test_write_and_read(self):
        req = IngestRequest(source="synthetic", start=date(2023, 1, 1), end=date(2023, 1, 31))
        adapter = SyntheticDataAdapter()
        raw = adapter.load_raw(req)
        norm = normalize_to_canonical(raw, "CN", "1d", "synthetic", "raw")
        path = write_normalized(norm, "CN", "1d", 2023, "test_ds_001")
        assert path.exists()
        loaded = read_normalized("test_ds_001")
        assert len(loaded) == len(norm)

    def test_manifest_write(self):
        req = IngestRequest(source="synthetic", start=date(2023, 1, 1), end=date(2023, 1, 31))
        adapter = SyntheticDataAdapter()
        raw = adapter.load_raw(req)
        norm = normalize_to_canonical(raw, "CN", "1d", "synthetic", "raw")
        quality = run_all_checks(norm, CANONICAL_COLUMNS)
        manifest = build_manifest(norm, "test_ds", "synthetic", "CN", "1d", "raw",
                                  quality, [], ["/tmp/test.parquet"], {})
        p = write_manifest(manifest, self.tmp)
        assert p.exists()

    def test_repeat_ingest_same_hash(self):
        req = IngestRequest(source="synthetic", start=date(2023, 1, 1), end=date(2023, 1, 31))
        adapter = SyntheticDataAdapter()
        raw1 = adapter.load_raw(req)
        raw2 = adapter.load_raw(req)
        norm1 = normalize_to_canonical(raw1, "CN", "1d", "synthetic", "raw")
        norm2 = normalize_to_canonical(raw2, "CN", "1d", "synthetic", "raw")
        q1 = run_all_checks(norm1, CANONICAL_COLUMNS)
        q2 = run_all_checks(norm2, CANONICAL_COLUMNS)
        m1 = build_manifest(norm1, "ds1", "synthetic", "CN", "1d", "raw", q1, [], ["/t1"], {})
        m2 = build_manifest(norm2, "ds2", "synthetic", "CN", "1d", "raw", q2, [], ["/t2"], {})
        assert m1.dataset_hash == m2.dataset_hash
