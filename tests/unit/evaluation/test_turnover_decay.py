"""Tests for rank turnover and decay curves."""
import numpy as np
import pandas as pd
import pytest
from qresearch.evaluation.turnover import compute_rank_turnover
from qresearch.evaluation.decay import compute_decay


def _make_factor_df(dates, values_dict):
    """Build factor DataFrame from dict of instrument→values."""
    rows = []
    for inst, vals in values_dict.items():
        for dt, v in zip(dates, vals):
            rows.append({"instrument": inst, "datetime": pd.Timestamp(dt), "factor_value": v})
    return pd.DataFrame(rows)


class TestTurnover:
    def test_first_date_nan(self):
        df = _make_factor_df(
            ["2023-01-03", "2023-01-04", "2023-01-05"],
            {"A": [1, 2, 3], "B": [3, 2, 1], "C": [2, 2, 2]},
        )
        to = compute_rank_turnover(df, min_common=2)
        assert len(to) == 2  # 3 dates → 2 pairs

    def test_unchanged_ranks_zero(self):
        df = _make_factor_df(
            ["2023-01-03", "2023-01-04"],
            {"A": [1, 1], "B": [2, 2], "C": [3, 3]},
        )
        to = compute_rank_turnover(df, min_common=2)
        assert to["rank_turnover"].iloc[0] == pytest.approx(0.0, abs=0.01)

    def test_range(self):
        df = _make_factor_df(
            ["2023-01-03", "2023-01-04"],
            {"A": [1, 10], "B": [2, 9], "C": [3, 8]},
        )
        to = compute_rank_turnover(df, min_common=2)
        assert 0 <= to["rank_turnover"].iloc[0] <= 1
        assert to["rank_autocorrelation"].iloc[0] is not None


class TestDecay:
    def test_all_periods_kept(self):
        df = _make_factor_df(
            pd.date_range("2023-01-03", periods=100, freq="B"),
            {f"S{i}": np.random.RandomState(i).randn(100) for i in range(5)},
        )
        result = compute_decay(df, "label_test_ds", "demo")
        assert len(result) == 6  # [1,2,3,5,10,20]
        assert result["holding_period_days"].tolist() == [1, 2, 3, 5, 10, 20]

    def test_longer_period_lower_coverage(self):
        df = _make_factor_df(
            pd.date_range("2023-01-03", periods=50, freq="B"),
            {f"S{i}": np.random.RandomState(i).randn(50) for i in range(3)},
        )
        result = compute_decay(df, "label_test_ds", "demo")
        cov = result["label_coverage"].values
        # Later periods generally have lower coverage due to tail NaN
        assert cov[-1] <= cov[0] + 0.05  # Allow small fluctuations
