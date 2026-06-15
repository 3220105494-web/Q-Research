"""Tests for BaoStock raw/adjusted price separation using fake client."""
import pandas as pd

from qresearch.data.normalization import normalize_to_canonical
from qresearch.data.quality import run_all_checks
from qresearch.data.schemas import CANONICAL_COLUMNS


class FakeBaoStockResponse:
    """Simulate baostock responses for testing raw/adjusted separation."""

    @staticmethod
    def raw_data():
        """Return raw (unadjusted) price data."""
        return pd.DataFrame({
            "code": ["000001", "000001"],
            "date": ["2023-01-03", "2023-01-04"],
            "open": [10.0, 11.0],
            "high": [12.0, 12.0],
            "low": [9.0, 10.0],
            "close": [10.0, 11.0],
            "preclose": [9.5, 10.0],
            "volume": [1e6, 1.2e6],
            "amount": [1e7, 1.3e7],
            "turn": [1.0, 1.2],
            "tradestatus": [1, 1],
            "pctChg": [0, 10],
            "isST": [0, 0],
            "adjustflag": [3, 3],
        })

    @staticmethod
    def adj_data():
        """Return adjusted (qfq) price data — notably different from raw."""
        return pd.DataFrame({
            "code": ["000001", "000001"],
            "date": ["2023-01-03", "2023-01-04"],
            "open": [100.0, 110.0],
            "high": [120.0, 120.0],
            "low": [90.0, 100.0],
            "close": [100.0, 110.0],
            "preclose": [95.0, 100.0],
            "adjustflag": [2, 2],
        })


def _merge_raw_adj(raw, adj):
    """Simulate baostock adapter merge logic."""
    merged = raw.merge(
        adj[["code", "date", "open", "high", "low", "close", "preclose"]],
        on=["code", "date"], how="left", suffixes=("", "_adj"),
    )
    merged = merged.rename(columns={
        "code": "instrument",
        "date": "datetime",
        "open": "open_raw", "high": "high_raw", "low": "low_raw",
        "close": "close_raw", "preclose": "preclose_raw",
        "open_adj": "open_adj", "high_adj": "high_adj",
        "low_adj": "low_adj", "close_adj": "close_adj",
        "preclose_adj": "preclose_adj",
    })
    merged["source"] = "baostock"
    merged["source_adjustment"] = "qfq"
    merged["datetime"] = pd.to_datetime(merged["datetime"])
    merged["instrument"] = merged["instrument"].astype(str)
    return merged


class TestRawAdjustedSeparation:
    def test_raw_not_overwritten_by_adjusted(self):
        raw = FakeBaoStockResponse.raw_data()
        adj = FakeBaoStockResponse.adj_data()
        merged = _merge_raw_adj(raw, adj)
        assert merged["close_raw"].iloc[0] == 10.0
        assert merged["close_adj"].iloc[0] == 100.0

    def test_adjusted_not_used_as_execution_price(self):
        raw = FakeBaoStockResponse.raw_data()
        adj = FakeBaoStockResponse.adj_data()
        merged = _merge_raw_adj(raw, adj)
        # Execution (raw) price should differ from adjusted
        assert merged["close_raw"].iloc[0] != merged["close_adj"].iloc[0]

    def test_raw_adjusted_key_mismatch_is_reported(self):
        raw = FakeBaoStockResponse.raw_data()
        adj = FakeBaoStockResponse.adj_data()
        # Remove one row from adj to create key mismatch
        adj_mismatched = adj.iloc[:1]
        merged = _merge_raw_adj(raw, adj_mismatched)
        norm = normalize_to_canonical(merged, "CN", "1d", "baostock", "qfq")
        assert norm["close_adj"].isna().sum() >= 1  # One row missing adjusted

    def test_merge_preserves_both_price_sets(self):
        raw = FakeBaoStockResponse.raw_data()
        adj = FakeBaoStockResponse.adj_data()
        merged = _merge_raw_adj(raw, adj)
        norm = normalize_to_canonical(merged, "CN", "1d", "baostock", "qfq")
        assert "close_raw" in norm.columns
        assert "close_adj" in norm.columns
        assert norm["close_raw"].notna().all()
        assert norm["close_adj"].notna().all()

    def test_quality_report_detects_adjusted_gaps(self):
        raw = FakeBaoStockResponse.raw_data()
        adj_missing = FakeBaoStockResponse.adj_data().iloc[:0]
        merged = _merge_raw_adj(raw, adj_missing)
        norm = normalize_to_canonical(merged, "CN", "1d", "baostock", "qfq")
        report = run_all_checks(norm, CANONICAL_COLUMNS)
        # Should have warnings about adjusted coverage
        assert any("close_adj" in str(i.field) for i in report.issues)
