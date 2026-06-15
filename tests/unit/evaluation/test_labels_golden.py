"""Golden tests for forward labels — manually verifiable values."""
import numpy as np
import pandas as pd
import pytest

from qresearch.evaluation.labels import compute_labels, compute_label_hash
from qresearch.evaluation.models import ForwardLabelConfig


@pytest.fixture(scope="module")
def manual_ds() -> str:
    """Single stock, 8 days, known prices: D0-D7 open_raw = 10-17."""
    dates = pd.date_range("2023-01-02", periods=8, freq="B")
    data = []
    for i, d in enumerate(dates):
        p = float(10 + i)
        data.append({"instrument": "A", "datetime": d, "open_raw": p, "close_adj": p,
                     "open_adj": p, "high_raw": p, "low_raw": p, "close_raw": p,
                     "preclose_raw": p, "volume": 1e6, "amount": p * 1e6, "turnover_rate": 0.5,
                     "source": "test", "source_adjustment": "qfq",
                     "ingested_at": pd.Timestamp("2024-01-01"),
                     "available_at": d, "market": "CN", "frequency": "1d",
                     "schema_version": "1.0.0", "trade_status": "1", "is_st": 0, "tradable": True})
    df = pd.DataFrame(data)
    for c in ["open_adj", "high_adj", "low_adj", "close_adj"]:
        if c not in df.columns: df[c] = df["close_raw"]
    from qresearch.data.storage import write_normalized
    write_normalized(df, "CN", "1d", 2023, "golden_label_ds")
    return "golden_label_ds"


class TestGoldenLabels:
    def test_entry_is_t_plus_lag(self, manual_ds):
        cfg = ForwardLabelConfig(execution_lag_days=1, holding_period_days=5)
        df = compute_labels(manual_ds, cfg)
        grp = df[df["instrument"] == "A"].reset_index(drop=True)
        # D0 signal → entry D1
        assert grp["entry_price"].iloc[0] == 11.0

    def test_exit_is_t_plus_lag_plus_h(self, manual_ds):
        cfg = ForwardLabelConfig(execution_lag_days=1, holding_period_days=5)
        df = compute_labels(manual_ds, cfg)
        grp = df[df["instrument"] == "A"].reset_index(drop=True)
        # D0 signal: t+1=11, exit t+6=16
        assert grp["exit_price"].iloc[0] == 16.0
        assert grp["forward_return"].iloc[0] == pytest.approx(16.0 / 11.0 - 1)

    def test_no_off_by_one(self, manual_ds):
        cfg = ForwardLabelConfig(execution_lag_days=1, holding_period_days=5)
        df = compute_labels(manual_ds, cfg)
        grp = df[df["instrument"] == "A"].reset_index(drop=True)
        # D1 signal → entry D2=12, exit D7=17
        assert grp["entry_price"].iloc[1] == 12.0
        assert grp["exit_price"].iloc[1] == 17.0

    def test_tail_rows_preserved(self, manual_ds):
        cfg = ForwardLabelConfig(execution_lag_days=1, holding_period_days=5)
        df = compute_labels(manual_ds, cfg)
        assert len(df) == 8  # All rows preserved
        assert df["forward_return"].iloc[-1] is None or pd.isna(df["forward_return"].iloc[-1])

    def test_shift_isolated_by_instrument(self, manual_ds):
        cfg = ForwardLabelConfig(execution_lag_days=1, holding_period_days=5)
        df = compute_labels(manual_ds, cfg)
        a_vals = df[df["instrument"] == "A"]["forward_return"].values
        assert len(a_vals) == 8


class TestAlignment:
    def test_uses_instrument_and_datetime(self):
        fv = pd.DataFrame({"instrument": ["A", "B"], "datetime": pd.to_datetime(["2023-01-03", "2023-01-03"]),
                           "factor_value": [1.0, 2.0]})
        lb = pd.DataFrame({"instrument": ["B", "A"], "datetime": pd.to_datetime(["2023-01-03", "2023-01-03"]),
                           "forward_return": [0.05, 0.03], "label_valid": True,
                           "invalid_reason": None})
        from qresearch.evaluation.alignment import align
        merged = align(fv, lb)
        assert len(merged) == 2

    def test_outer_preserves_factor_only(self):
        fv = pd.DataFrame({"instrument": ["A", "B"], "datetime": pd.to_datetime(["2023-01-03", "2023-01-03"]),
                           "factor_value": [1.0, 2.0]})
        lb = pd.DataFrame({"instrument": ["A"], "datetime": pd.to_datetime(["2023-01-03"]),
                           "forward_return": [0.05], "label_valid": True,
                           "invalid_reason": None})
        from qresearch.evaluation.alignment import align
        merged = align(fv, lb)
        assert len(merged) == 2

    def test_duplicate_factor_keys_cause_duplicate_rows(self):
        fv = pd.DataFrame({"instrument": ["A", "A"], "datetime": pd.to_datetime(["2023-01-03", "2023-01-03"]),
                           "factor_value": [1.0, 2.0]})
        lb = pd.DataFrame({"instrument": ["A"], "datetime": pd.to_datetime(["2023-01-03"]),
                           "forward_return": [0.05], "label_valid": True,
                           "invalid_reason": None})
        from qresearch.evaluation.alignment import align
        merged = align(fv, lb)
        assert len(merged) >= 2
