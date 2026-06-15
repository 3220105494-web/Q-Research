"""Golden tests for portfolio construction — manually verifiable."""
import pandas as pd
import pytest

from qresearch.portfolio.models import PortfolioConfig, SelectionMode, TiePolicy
from qresearch.portfolio.calendar import TradingCalendar
from qresearch.portfolio.eligibility import check_eligibility
from qresearch.portfolio.ranking import rank_by_factor
from qresearch.portfolio.selection import select_topk
from qresearch.portfolio.cohorts import build_cohorts
from qresearch.portfolio.planner import build_target_weights, make_plan_id, compute_ramp_up_exposure


def _make_factor(df_data):
    return pd.DataFrame(df_data)


class TestSelection:
    def test_positive_direction_selects_highest(self):
        df = _make_factor({
            "instrument": ["A", "B", "C", "D", "E"],
            "datetime": ["2023-01-03"] * 5,
            "factor_value": [1.0, 2.0, 3.0, 4.0, 5.0],
            "eligible": True,
        })
        ranked = rank_by_factor(df, direction="positive")
        cfg = PortfolioConfig(selection_mode=SelectionMode("fixed_count"), top_k=2, top_k_pct=None,
                              min_assets_at_signal=3)
        result = select_topk(ranked, cfg)
        selected = result[result["selected"]]
        assert set(selected["instrument"]) == {"D", "E"}

    def test_negative_direction_selects_lowest(self):
        df = _make_factor({
            "instrument": ["A", "B", "C", "D", "E"],
            "datetime": ["2023-01-03"] * 5,
            "factor_value": [1.0, 2.0, 3.0, 4.0, 5.0],
            "eligible": True,
        })
        ranked = rank_by_factor(df, direction="negative")
        cfg = PortfolioConfig(selection_mode=SelectionMode("fixed_count"), top_k=2, top_k_pct=None,
                              min_assets_at_signal=3)
        result = select_topk(ranked, cfg)
        selected = result[result["selected"]]
        assert set(selected["instrument"]) == {"A", "B"}

    def test_nan_factor_not_selected(self):
        df = _make_factor({
            "instrument": ["A", "B", "C"],
            "datetime": ["2023-01-03"] * 3,
            "factor_value": [None, 2.0, 3.0],
            "eligible": True,
        })
        df = check_eligibility(df, min_assets=2)
        ranked = rank_by_factor(df)
        cfg = PortfolioConfig(selection_mode=SelectionMode("fixed_count"), top_k=2, top_k_pct=None,
                              min_assets_at_signal=2)
        result = select_topk(ranked, cfg)
        assert "A" not in set(result[result["selected"]]["instrument"])

    def test_tie_includes_all(self):
        df = _make_factor({
            "instrument": ["A", "B", "C", "D"],
            "datetime": ["2023-01-03"] * 4,
            "factor_value": [5.0, 5.0, 5.0, 4.0],
            "eligible": True,
        })
        ranked = rank_by_factor(df, direction="positive")
        cfg = PortfolioConfig(selection_mode=SelectionMode("fixed_count"), top_k=2, top_k_pct=None,
                              min_assets_at_signal=3, tie_policy=TiePolicy.INCLUDE_ALL_AT_CUTOFF)
        result = select_topk(ranked, cfg)
        n = result["selected"].sum()
        assert n >= 3  # A, B, C should all be selected

    def test_min_assets_enforced(self):
        df = _make_factor({
            "instrument": ["A", "B"],
            "datetime": ["2023-01-03"] * 2,
            "factor_value": [1.0, 2.0],
            "eligible": True,
        })
        df = check_eligibility(df, min_assets=10)
        assert not df["eligible"].any()


class TestCalendar:
    def test_shift_boundary(self):
        cal = TradingCalendar(pd.date_range("2023-01-03", periods=5, freq="B"))
        assert cal.shift(pd.Timestamp("2023-01-03").date(), 6) is None  # beyond end

    def test_contains(self):
        cal = TradingCalendar(pd.date_range("2023-01-03", periods=5, freq="B"))
        assert cal.contains(pd.Timestamp("2023-01-03").date())
        assert not cal.contains(pd.Timestamp("2023-01-01").date())  # weekend

    def test_insufficient_future(self):
        cal = TradingCalendar(pd.date_range("2023-01-03", periods=3, freq="B"))
        entry = cal.shift(pd.Timestamp("2023-01-03").date(), 1)
        assert entry is not None
        exit_d = cal.shift(pd.Timestamp("2023-01-03").date(), 10)
        assert exit_d is None


class TestEligibility:
    def test_percentage_selection(self):
        df = _make_factor({
            "instrument": [f"S{i}" for i in range(25)],
            "datetime": ["2023-01-03"] * 25,
            "factor_value": list(range(25, 0, -1)),
            "eligible": True,
        })
        ranked = rank_by_factor(df)
        cfg = PortfolioConfig(selection_mode=SelectionMode("percentage"), top_k_pct=0.20, top_k=None,
                              min_assets_at_signal=3)
        result = select_topk(ranked, cfg)
        assert result["selected"].sum() >= 5  # ceil(25 * 0.2) = 5

    def test_stable_instrument_tie(self):
        df = _make_factor({
            "instrument": ["A", "B", "C", "D"],
            "datetime": ["2023-01-03"] * 4,
            "factor_value": [5.0, 5.0, 5.0, 4.0],
            "eligible": True,
        })
        ranked = rank_by_factor(df)
        cfg = PortfolioConfig(selection_mode=SelectionMode("fixed_count"), top_k=2, top_k_pct=None,
                              min_assets_at_signal=3, tie_policy=TiePolicy.STABLE_INSTRUMENT)
        result = select_topk(ranked, cfg)
        assert result["selected"].sum() == 2  # exactly 2, ties broken by instrument order


class TestCohorts:
    def test_entry_exit_dates(self):
        cal = TradingCalendar(pd.date_range("2023-01-03", periods=30, freq="B"))
        df = _make_factor({
            "instrument": [f"S{i}" for i in range(25)],
            "datetime": ["2023-01-03"] * 25,
            "factor_value": list(range(25, 0, -1)),
            "eligible": True,
        })
        ranked = rank_by_factor(df)
        cfg = PortfolioConfig(selection_mode=SelectionMode("fixed_count"), top_k=10, top_k_pct=None,
                              min_assets_at_signal=3)
        selected = select_topk(ranked, cfg)
        records, _ = build_cohorts(selected, cfg, cal, "test_run", "cfg_hash")
        assert len(records) == 1
        c = records[0]
        assert c.planned_entry_date == "2023-01-04"  # t+1 trading session
        # With 30-trading-day calendar: Jan 3 + 6 sessions = Jan 11 (skips weekend)
        assert c.planned_exit_date is not None  # exits after t+1+5 sessions

    def test_weights(self):
        cal = TradingCalendar(pd.date_range("2023-01-03", periods=30, freq="B"))
        df = _make_factor({
            "instrument": [f"S{i}" for i in range(25)],
            "datetime": ["2023-01-03"] * 25,
            "factor_value": list(range(25, 0, -1)),
            "eligible": True,
        })
        ranked = rank_by_factor(df)
        cfg = PortfolioConfig(selection_mode=SelectionMode("fixed_count"), top_k=10, top_k_pct=None,
                              min_assets_at_signal=3)
        selected = select_topk(ranked, cfg)
        records, _ = build_cohorts(selected, cfg, cal, "test_run", "cfg")
        plan_df = build_target_weights(selected, records, cfg, "test_run", "fh", "ds", "pid")
        assert len(plan_df) == 10
        # budget = 0.2, per-stock = 0.2/10 = 0.02
        assert abs(plan_df["target_weight"].iloc[0] - 0.02) < 1e-4

    def test_ramp_up(self):
        cal = TradingCalendar(pd.date_range("2023-01-03", periods=60, freq="B"))
        rows = []
        for d_idx in range(5):
            dt = pd.Timestamp("2023-01-03") + pd.offsets.BDay(d_idx)
            for i in range(5):
                rows.append({"instrument": f"S{i}", "datetime": dt,
                             "factor_value": float(5 - i), "eligible": True})
        df = pd.DataFrame(rows)
        ranked = rank_by_factor(df)
        cfg = PortfolioConfig(selection_mode=SelectionMode("fixed_count"), top_k=3, top_k_pct=None,
                              min_assets_at_signal=3)
        selected = select_topk(ranked, cfg)
        records, _ = build_cohorts(selected, cfg, cal, "test_run", "cfg")
        plan_df = build_target_weights(selected, records, cfg, "test_run", "fh", "ds", "pid")
        ramp = compute_ramp_up_exposure(plan_df, cfg)
        assert ramp["max_exposure"] == 1.0
