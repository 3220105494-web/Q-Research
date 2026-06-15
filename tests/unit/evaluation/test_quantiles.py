"""Tests for quantile return analysis."""
import numpy as np
import pandas as pd
import pytest
from qresearch.evaluation.quantiles import compute_quantile_returns, compute_quantile_summary


def _mk(fv, fr):
    n = len(fv)
    return pd.DataFrame({
        "instrument": [f"S{i:02d}" for i in range(n)],
        "datetime": ["2023-01-03"] * n,
        "factor_value": fv, "forward_return": fr,
        "factor_valid": True, "label_valid": True, "evaluation_valid": True,
    })


class TestQuantiles:
    def test_is_per_date(self):
        n = 20
        fv = np.arange(n, dtype=float)
        fr = np.linspace(0.01, 0.10, n)
        rows1 = _mk(fv, fr)
        rows2 = _mk(fv, fr * 1.1)
        rows2["datetime"] = "2023-01-04"
        df = pd.concat([rows1, rows2])
        qdf = compute_quantile_returns(df, n_quantiles=5, min_assets=5)
        assert len(qdf) >= 5

    def test_equal_factor_values_not_randomly_split(self):
        fv = np.array([1, 1, 1, 2, 2, 3])
        fr = np.array([0.01, 0.01, 0.01, 0.02, 0.02, 0.03])
        qdf = compute_quantile_returns(_mk(fv, fr), n_quantiles=5, min_assets=3)
        assert qdf["actual_quantiles"].iloc[0] < 5  # Reports fewer than requested

    def test_high_minus_low(self):
        fv = np.linspace(0, 1, 20)
        fr = fv * 0.1
        qdf = compute_quantile_returns(_mk(fv, fr), n_quantiles=5, min_assets=5)
        s = compute_quantile_summary(qdf)
        assert s["high_minus_low"] is not None

    def test_input_order_invariant(self):
        fv = np.linspace(0, 1, 20)
        fr = fv * 0.1
        q1 = compute_quantile_returns(_mk(fv, fr), n_quantiles=5, min_assets=5)
        idx = np.random.RandomState(42).permutation(20)
        q2 = compute_quantile_returns(_mk(fv[idx], fr[idx]), n_quantiles=5, min_assets=5)
        s1 = compute_quantile_summary(q1)
        s2 = compute_quantile_summary(q2)
        assert s1["high_minus_low"] == pytest.approx(s2["high_minus_low"], abs=0.01)
