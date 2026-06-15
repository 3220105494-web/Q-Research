"""Golden tests for forward labels."""
import numpy as np
import pandas as pd
import pytest
from qresearch.evaluation.labels import compute_labels, compute_label_hash
from qresearch.evaluation.models import ForwardLabelConfig


@pytest.fixture(scope="module")
def tiny_ds() -> str:
    """Create tiny dataset for label testing."""
    stocks = ["A", "B"]
    dates = pd.date_range("2023-01-03", periods=15, freq="B")
    data = []
    for s in stocks:
        p = 10.0
        for i, d in enumerate(dates):
            p = p + 0.1 * (i + 1)
            data.append({"instrument": s, "datetime": d, "open_raw": p, "close_adj": p,
                         "open_adj": p, "high_raw": p, "low_raw": p, "close_raw": p,
                         "preclose_raw": p, "volume": 1e6, "amount": p * 1e6, "turnover_rate": 0.5,
                         "source": "test", "source_adjustment": "qfq", "ingested_at": pd.Timestamp("2024-01-01"),
                         "available_at": d, "market": "CN", "frequency": "1d",
                         "schema_version": "1.0.0", "trade_status": "1", "is_st": 0, "tradable": True})
    df = pd.DataFrame(data)
    for c in ["open_adj","high_adj","low_adj","close_adj"]:
        if c not in df.columns: df[c] = df["close_raw"]
    from qresearch.data.storage import write_normalized
    write_normalized(df, "CN", "1d", 2023, "label_test_ds")
    return "label_test_ds"


class TestLabels:
    def test_entry_is_next_open(self, tiny_ds):
        cfg = ForwardLabelConfig(holding_period_days=5, execution_lag_days=1)
        df = compute_labels(tiny_ds, cfg)
        grp = df[df["instrument"] == "A"]
        # t=0 signal → entry at t+1
        assert (grp["entry_datetime"].iloc[0] - grp["datetime"].iloc[0]).days >= 1

    def test_holding_period_off_by_one(self, tiny_ds):
        cfg = ForwardLabelConfig(holding_period_days=5, execution_lag_days=1)
        df = compute_labels(tiny_ds, cfg)
        grp = df[df["instrument"] == "A"]
        # entry t+1, exit t+1+5 = t+6
        days = (grp["exit_datetime"].iloc[0] - grp["entry_datetime"].iloc[0]).days
        assert days >= 5

    def test_tail_rows_nan(self, tiny_ds):
        cfg = ForwardLabelConfig(holding_period_days=5, execution_lag_days=1)
        df = compute_labels(tiny_ds, cfg)
        grp = df[df["instrument"] == "A"]
        assert grp["forward_return"].iloc[-1] is None or pd.isna(grp["forward_return"].iloc[-1])

    def test_label_isolated_by_instrument(self, tiny_ds):
        cfg = ForwardLabelConfig(holding_period_days=5)
        df = compute_labels(tiny_ds, cfg)
        a_labels = df[df["instrument"] == "A"]["forward_return"].values
        b_labels = df[df["instrument"] == "B"]["forward_return"].values
        assert not np.array_equal(a_labels, b_labels)

    def test_hash_stable(self, tiny_ds):
        cfg = ForwardLabelConfig(holding_period_days=5)
        h1 = compute_label_hash(cfg, tiny_ds)
        h2 = compute_label_hash(cfg, tiny_ds)
        assert h1 == h2

    def test_different_holding_different_hash(self, tiny_ds):
        h1 = compute_label_hash(ForwardLabelConfig(holding_period_days=5), tiny_ds)
        h2 = compute_label_hash(ForwardLabelConfig(holding_period_days=10), tiny_ds)
        assert h1 != h2
