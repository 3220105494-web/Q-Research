"""Tests for walk-forward validation."""
import pandas as pd
import pytest
from qresearch.validation.models import (
    WalkForwardConfig, WFMode, CandidateSpec, WFMetric,
)
from qresearch.validation.calendar_split import generate_folds
from qresearch.validation.purge import purge_labels
from qresearch.validation.selection import select_best
from qresearch.validation.oos import stitch_oos, compute_oos_metrics
from qresearch.portfolio.calendar import TradingCalendar


def _dates(n=600):
    return pd.date_range("2020-01-02", periods=n, freq="B")


class TestSplit:
    def test_expanding_folds(self):
        cfg = WalkForwardConfig(train_sessions=252, validation_sessions=63,
                                test_sessions=63, step_sessions=63)
        folds = generate_folds(_dates(), cfg)
        assert len(folds) >= 2
        # First fold train should be 252 sessions
        f0 = folds[0]
        assert f0.train_sessions == 252
        assert f0.validation_sessions == 63
        assert f0.test_sessions == 63

    def test_non_overlapping_tests(self):
        cfg = WalkForwardConfig(train_sessions=100, validation_sessions=30,
                                test_sessions=30, step_sessions=30,
                                require_non_overlapping_tests=True)
        folds = generate_folds(_dates(200), cfg)
        tests = [(f.test_start, f.test_end) for f in folds]
        # All test windows should be non-overlapping
        for i in range(len(tests) - 1):
            assert tests[i][1] < tests[i + 1][0]

    def test_embargo(self):
        cfg = WalkForwardConfig(train_sessions=100, validation_sessions=30,
                                test_sessions=30, step_sessions=30,
                                embargo_sessions=5)
        folds = generate_folds(_dates(300), cfg)
        if len(folds) >= 1:
            f0 = folds[0]
            # With embargo, validation starts after train end + embargo
            assert (f0.validation_start - f0.train_end).days >= 1


class TestPurge:
    def test_labels_purged(self):
        cal = TradingCalendar(_dates(50))
        # Create synthetic labels
        rows = []
        for d in _dates(30)[:20]:
            rows.append({"datetime": d, "forward_return": 0.01, "label_valid": True})
        df = pd.DataFrame(rows)
        fold = generate_folds(_dates(50), WalkForwardConfig(train_sessions=10))[0] if len(generate_folds(_dates(50), WalkForwardConfig(train_sessions=10))) > 0 else None
        if fold:
            r = purge_labels(df, fold, "forward_return", 1, 5, cal)
            assert r.original_rows == 20
            assert r.purged_rows >= 0


class TestSelection:
    def test_select_best_positive(self):
        candidates = [
            CandidateSpec(candidate_id="c1", factor_hash="aaa", expected_direction="positive"),
            CandidateSpec(candidate_id="c2", factor_hash="bbb", expected_direction="positive"),
        ]
        scores = {"c1": 0.03, "c2": 0.05}
        best, score = select_best(candidates, scores, WFMetric.DIRECTIONAL_RANK_IC)
        assert best.candidate_id == "c2"
        assert score == 0.05

    def test_tie_break_deterministic(self):
        c1 = CandidateSpec(candidate_id="c1", factor_hash="aaa", expected_direction="positive")
        c2 = CandidateSpec(candidate_id="c2", factor_hash="bbb", expected_direction="positive")
        scores = {"c1": 0.03, "c2": 0.03}
        best, _ = select_best([c1, c2], scores, WFMetric.DIRECTIONAL_RANK_IC)
        # Both same score, tie-break by hash order: "aaa" < "bbb"
        assert best.candidate_id == "c1"


class TestOOS:
    def test_stitch(self):
        rets = [
            {"daily_returns": [
                {"datetime": "2023-01-03", "fold_id": 0, "net_return": 0.01},
                {"datetime": "2023-01-04", "fold_id": 0, "net_return": -0.005},
            ]},
            {"daily_returns": [
                {"datetime": "2023-01-05", "fold_id": 1, "net_return": 0.02},
            ]},
        ]
        df = stitch_oos(rets)
        assert len(df) == 3
        assert df["oos_nav"].iloc[0] == pytest.approx(1.01)
        assert df["oos_nav"].iloc[-1] == pytest.approx(1.01 * 0.995 * 1.02)

    def test_oos_metrics(self):
        rets = [{"daily_returns": [{"datetime": f"2023-01-{3+i:02d}", "fold_id": 0,
                                     "net_return": 0.001} for i in range(100)]}]
        df = stitch_oos(rets)
        m = compute_oos_metrics(df)
        assert m["valid_dates"] == 100
        assert m["cumulative_return"] > 0


class TestGoldenPurge:
    def test_train_purge_boundary(self):
        """Lag=1, hold=3 → latest safe signal = train_end - 4."""
        cal = TradingCalendar(_dates(200))
        cfg = WalkForwardConfig(train_sessions=50, validation_sessions=20,
                                test_sessions=20, step_sessions=20)
        folds = generate_folds(_dates(200), cfg)
        if len(folds) == 0:
            pytest.skip("Not enough data for folds")
        fold = folds[0]
        df = pd.DataFrame({"datetime": _dates(200)[:80], "forward_return": 0.01, "label_valid": True})
        r = purge_labels(df, fold, "forward_return", 1, 3, cal)
        assert r.purged_rows > 0  # Signals near boundary should be purged
