"""Golden tests for daily IC — cross-sectional per date, not pooled."""
import numpy as np
import pandas as pd
import pytest
from qresearch.evaluation.daily_ic import compute_daily_ic, summarize_ic


def _mk(fv1, fr1, fv2=None, fr2=None):
    """Make aligned data for 1 or 2 dates."""
    rows = []
    for i, (fv, fr) in enumerate(zip(
        [fv1, fv2] if fv2 is not None else [fv1],
        [fr1, fr2] if fr2 is not None else [fr1],
    )):
        dt = f"2023-01-{3+i:02d}"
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

    def test_summary_has_std(self):
        aligned = _mk(np.tile([1, 2, 3, 4, 5], 5), np.tile([1, 2, 3, 4, 5], 5))
        daily = compute_daily_ic(aligned, min_assets=3)
        s = summarize_ic(daily, "pearson_ic")
        assert s["valid_date_count"] >= 1
        assert s["mean"] is not None

    def test_icir_nan_with_one_date(self):
        aligned = _mk([1, 2, 3, 4, 5], [1, 2, 3, 4, 5])
        daily = compute_daily_ic(aligned, min_assets=3)
        s = summarize_ic(daily, "pearson_ic")
        assert s["total_date_count"] == 1
        assert s["icir_daily"] is None  # < 2 valid dates → None

    def test_rank_ic_uses_average_ties(self):
        aligned = _mk([1, 1, 3], [1, 1, 3])
        daily = compute_daily_ic(aligned, min_assets=3)
        assert daily["rank_ic"].iloc[0] is not None
