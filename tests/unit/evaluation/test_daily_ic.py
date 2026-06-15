"""Golden tests for daily IC computation."""
import numpy as np
import pandas as pd
import pytest
from qresearch.evaluation.daily_ic import compute_daily_ic, summarize_ic


class TestDailyIC:
    def test_perfect_positive_rank(self):
        """Perfectly ranked: IC should approach 1."""
        aligned = _make_aligned(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), np.array([0.01, 0.02, 0.03, 0.04, 0.05]))
        daily = compute_daily_ic(aligned, min_assets=3)
        assert daily["rank_ic"].iloc[0] == pytest.approx(1.0, abs=0.01)

    def test_perfect_negative_rank(self):
        aligned = _make_aligned(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), np.array([0.05, 0.04, 0.03, 0.02, 0.01]))
        daily = compute_daily_ic(aligned, min_assets=3)
        assert daily["rank_ic"].iloc[0] == pytest.approx(-1.0, abs=0.01)

    def test_constant_factor_returns_nan(self):
        aligned = _make_aligned(np.array([5.0, 5.0, 5.0, 5.0, 5.0]), np.array([0.01, 0.02, 0.03, 0.04, 0.05]))
        daily = compute_daily_ic(aligned, min_assets=3)
        assert pd.isna(daily["pearson_ic"].iloc[0])

    def test_insufficient_assets(self):
        aligned = _make_aligned(np.array([1.0, 2.0]), np.array([0.01, 0.02]))
        daily = compute_daily_ic(aligned, min_assets=10)
        assert daily["status"].iloc[0] == "INSUFFICIENT_ASSETS"

    def test_summary_with_multiple_dates(self):
        np.random.seed(42)
        fv = np.random.randn(30) * 0.1
        fr = fv * 0.5 + np.random.randn(30) * 0.05
        dates = [f"2023-01-{d:02d}" for d in range(3, 6)] * 10
        aligned = _make_aligned(fv, fr, dates=dates)
        daily = compute_daily_ic(aligned, min_assets=3)
        assert len(daily) >= 2
        s = summarize_ic(daily, "pearson_ic")
        assert s["valid_date_count"] >= 2
        assert s["mean"] is not None


def _make_aligned(fv, fr, dates=None):
    n = len(fv)
    if dates is None:
        dates = ["2023-01-03"] * n
    return pd.DataFrame({
        "instrument": [f"S{i:02d}" for i in range(n)],
        "datetime": dates,
        "factor_value": fv,
        "forward_return": fr,
        "factor_valid": True,
        "label_valid": True,
        "evaluation_valid": True,
    })
