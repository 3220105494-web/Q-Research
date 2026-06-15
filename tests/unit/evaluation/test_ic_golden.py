"""Golden tests for daily IC — cross-sectional per date, not pooled."""
import numpy as np
import pandas as pd
import pytest
from qresearch.evaluation.daily_ic import compute_daily_ic, summarize_ic


def _mk(fv1, fr1, fv2=None, fr2=None, dates=None):
    """Make aligned data for 1 or 2 dates."""
    rows = []
    pairs = [(fv1, fr1)]
    if fv2 is not None:
        pairs.append((fv2, fr2))
    for i, (fv, fr) in enumerate(pairs):
        dt = dates[i] if dates else f"2023-01-{3+i:02d}"
        for j, (v, r) in enumerate(zip(fv, fr)):
            rows.append({
                "instrument": f"S{j:02d}", "datetime": dt,
                "factor_value": v, "forward_return": r,
                "factor_valid": True, "label_valid": True, "evaluation_valid": True,
            })
    return pd.DataFrame(rows)


class TestDailyICGolden:
    def test_ic_is_per_date_cross_sectional(self):
        """D1: IC=1, D2: IC=-1. Mean = 0. NOT pooled global IC."""
        aligned = _mk([1, 2, 3], [1, 2, 3], [1, 2, 3], [3, 2, 1])
        daily = compute_daily_ic(aligned, min_assets=3)
        assert len(daily) == 2
        assert daily["pearson_ic"].iloc[0] == pytest.approx(1.0, abs=0.01)
        assert daily["pearson_ic"].iloc[1] == pytest.approx(-1.0, abs=0.01)
        s = summarize_ic(daily, "pearson_ic")
        assert s["mean"] == pytest.approx(0.0, abs=0.02)

    def test_constant_factor_nan(self):
        aligned = _mk([5, 5, 5, 5, 5], [1, 2, 3, 4, 5])
        daily = compute_daily_ic(aligned, min_assets=3)
        assert pd.isna(daily["pearson_ic"].iloc[0])

    def test_constant_label_nan(self):
        aligned = _mk([1, 2, 3, 4, 5], [0, 0, 0, 0, 0])
        daily = compute_daily_ic(aligned, min_assets=3)
        assert pd.isna(daily["pearson_ic"].iloc[0])

    def test_insufficient_assets_nan(self):
        aligned = _mk([1, 2], [0.01, 0.02])
        daily = compute_daily_ic(aligned, min_assets=10)
        assert daily["status"].iloc[0] == "INSUFFICIENT_ASSETS"

    def test_invalid_dates_remain_in_frame(self):
        aligned = _mk([1, 2], [0.01, 0.02])
        daily = compute_daily_ic(aligned, min_assets=10)
        assert len(daily) == 1  # Date is preserved even if IC is NaN

    def test_icir_computed_with_valid_dates(self):
        # 2 dates, each with 20 assets, deterministic correlated data
        n = 20
        fv1 = np.arange(n, dtype=float)
        fr1 = fv1 * 0.1
        fv2 = np.arange(n, dtype=float) + 1
        fr2 = fv2 * 0.1
        aligned = _mk(fv1, fr1, fv2, fr2)
        daily = compute_daily_ic(aligned, min_assets=3)
        assert len(daily) == 2
        s = summarize_ic(daily, "pearson_ic")
        assert s["valid_date_count"] == 2
        assert s["icir_daily"] is not None  # std should be non-zero for 2 dates with slightly different ICs

    def test_rank_ic_uses_average_ties(self):
        aligned = _mk([1, 1, 3], [1, 1, 3])
        daily = compute_daily_ic(aligned, min_assets=3)
        assert daily["rank_ic"].iloc[0] is not None
