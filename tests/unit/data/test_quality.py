"""Tests for data quality checks."""
from datetime import date

import pandas as pd

from qresearch.data.adapters.synthetic import SyntheticDataAdapter
from qresearch.data.catalog import IngestRequest
from qresearch.data.quality import (
    Severity,
    check_ohlc,
    check_primary_key,
    check_schema,
    check_volume,
    run_all_checks,
)
from qresearch.data.schemas import CANONICAL_COLUMNS


class TestQualityChecks:
    def test_check_schema_missing(self):
        df = pd.DataFrame({"a": [1]})
        issues = check_schema(df, ["a", "b"])
        assert any(i.severity == Severity.BLOCKING for i in issues)

    def test_check_primary_key_duplicate(self):
        df = pd.DataFrame({"instrument": ["A", "A"], "datetime": [pd.Timestamp("2023-01-01")] * 2})
        issues = check_primary_key(df)
        assert any(i.code == "DUPLICATE_KEY" for i in issues)

    def test_check_ohlc_negative(self):
        df = pd.DataFrame({"close_raw": [-1.0], "high_raw": [1.0], "low_raw": [1.0]})
        issues = check_ohlc(df)
        assert any(i.code == "NEGATIVE_PRICE" for i in issues)

    def test_check_high_lt_low(self):
        df = pd.DataFrame({"high_raw": [1.0], "low_raw": [2.0]})
        issues = check_ohlc(df)
        assert any(i.code == "HIGH_LT_LOW" for i in issues)

    def test_check_volume_negative(self):
        df = pd.DataFrame({"volume": [-100]})
        issues = check_volume(df)
        assert any(i.code == "NEGATIVE_VOLUME" for i in issues)

    def test_normal_data_passes(self):
        req = IngestRequest(source="synthetic", start=date(2023, 1, 1), end=date(2023, 6, 30))
        adapter = SyntheticDataAdapter()
        raw = adapter.load_raw(req)
        from qresearch.data.normalization import normalize_to_canonical
        norm = normalize_to_canonical(raw, "CN", "1d", "synthetic", "raw")
        report = run_all_checks(norm, CANONICAL_COLUMNS)
        assert report.passes

    def test_blocking_when_ohlc_invalid(self):
        req = IngestRequest(source="synthetic", start=date(2023, 1, 1), end=date(2023, 1, 10),
                            synthetic_config={"include_anomalies": True,
                                              "anomaly_config": {"negative_price": True}})
        adapter = SyntheticDataAdapter()
        raw = adapter.load_raw(req)
        from qresearch.data.normalization import normalize_to_canonical
        norm = normalize_to_canonical(raw, "CN", "1d", "synthetic", "raw")
        report = run_all_checks(norm, CANONICAL_COLUMNS)
        assert not report.passes
