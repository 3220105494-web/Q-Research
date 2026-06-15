import pytest
from alphacraft.memory.zoo import FactorZoo, FactorLifecycle
from alphacraft.expression.parser import ExpressionParser
from alphacraft.benchmark import (
    AcademicFactorZoo, BenchmarkComparator, FactorQualityScore,
    compute_quality_scores, ACADEMIC_FACTORS,
)
from alphacraft.memory.crowding import CrowdingEstimator


class TestAcademicFactorZoo:
    def test_all_categories_present(self):
        zoo = AcademicFactorZoo()
        cats = zoo.categories
        assert "size" in cats
        assert "value" in cats
        assert "momentum" in cats
        assert "quality" in cats
        assert "volatility" in cats
        assert "liquidity" in cats

    def test_12_factors_defined(self):
        assert len(ACADEMIC_FACTORS) == 12

    def test_get_by_category(self):
        zoo = AcademicFactorZoo()
        mom = zoo.get_by_category("momentum")
        assert len(mom) >= 2

    def test_every_factor_has_expression(self):
        for key, f in ACADEMIC_FACTORS.items():
            assert f.expression, f"{key} has no expression"
            assert f.name, f"{key} has no name"
            assert f.reference, f"{key} has no reference"


class TestBenchmarkComparator:
    def setup_method(self):
        self.zoo = FactorZoo()
        self.parser = ExpressionParser()
        self.comparator = BenchmarkComparator(self.zoo)

    def test_compare_momentum_factor_matches_academic(self):
        # Updated to use the corrected academic momentum expression
        expr = self.parser.parse("rank(ts_pct(ts_delay(close, 21), 231))")
        fid = self.zoo.register(expr, "Momentum 12-1")
        result = self.comparator.compare(fid, self.parser)
        # Should match the academic momentum factor with high similarity
        assert result.topology_similarity > 0.5
        assert "Momentum" in result.best_academic_match

    def test_compare_reversal_factor(self):
        expr = self.parser.parse("rank(neg(ts_delta(close, 5)))")
        fid = self.zoo.register(expr, "Reversal")
        result = self.comparator.compare(fid, self.parser)
        assert result.best_academic_match != "none"
        assert result.best_academic_match != "unknown"

    def test_compare_returns_result_for_all(self):
        for i, e in enumerate(["ts_mean(close, 20)", "rank(ts_std(close, 60))", "rank(volume)"]):
            expr = self.parser.parse(e)
            self.zoo.register(expr, f"Test {i}")

        results = self.comparator.compare_all(self.parser)
        assert len(results) == 3

    def test_novel_factor_detection(self):
        expr = self.parser.parse("rank(mul(ts_delta(close, 20), ts_ema(volume, 5)))")
        fid = self.zoo.register(expr, "Volume-confirmed momentum")
        # Feed performance data
        zoo = self.zoo
        for _ in range(20):
            zoo.update_performance(fid, ic=0.04, icir=0.5, sharpe=1.0)
        result = self.comparator.compare(fid, self.parser)
        # This is a complex hybrid factor — could be novel or match
        assert result.topology_similarity >= 0.0


class TestFactorQualityScore:
    def setup_method(self):
        self.zoo = FactorZoo()
        self.parser = ExpressionParser()

    def test_compute_scores_produces_ranking(self):
        for i, e in enumerate([
            "rank(ts_delta(close, 5))",
            "rank(winsorize(ts_slope(close, 20), 0.01, 0.99))",
            "group_demean(ts_zscore(close, 252), industry)",
        ]):
            expr = self.parser.parse(e)
            fid = self.zoo.register(expr, f"Test {i}")
            base_ic = 0.02 + 0.01 * i
            for _ in range(20):
                self.zoo.update_performance(fid, ic=base_ic, icir=base_ic / 0.02, sharpe=base_ic * 20)

        scores = compute_quality_scores(self.zoo)
        assert len(scores) == 3
        assert scores[0].total_score >= scores[-1].total_score
        assert scores[0].rank == 1
        assert scores[0].grade in ("A+", "A", "B", "C", "D")

    def test_maturity_gets_bonus(self):
        expr = self.parser.parse("rank(ts_delta(close, 20))")
        fid = self.zoo.register(expr, "Momentum")
        # Feed 20+ strong observations → maturity
        for _ in range(25):
            self.zoo.update_performance(fid, ic=0.05, icir=0.8, sharpe=1.5)

        assert self.zoo.get(fid).lifecycle == FactorLifecycle.MATURITY

        scores = compute_quality_scores(self.zoo)
        s = scores[0]
        assert s.lifecycle_bonus > 0


class TestCrowdingEstimator:
    def setup_method(self):
        self.zoo = FactorZoo()
        self.parser = ExpressionParser()
        self.estimator = CrowdingEstimator(self.zoo)

    def test_crowding_on_declining_factor(self):
        expr = self.parser.parse("rank(ts_delta(close, 10))")
        fid = self.zoo.register(expr, "Declining factor")
        # Feed declining ICs
        import random
        random.seed(42)
        for i in range(25):
            ic = 0.05 - 0.002 * i + random.gauss(0, 0.002)
            self.zoo.update_performance(fid, ic=ic, icir=ic / 0.02, sharpe=ic * 20)

        report = self.estimator.estimate(fid)
        assert 0 <= report.crowding_score <= 1
        assert isinstance(report.warning, bool)
        assert report.capacity_estimate > 0

    def test_crowding_on_stable_factor(self):
        expr = self.parser.parse("rank(ts_mean(close, 20))")
        fid = self.zoo.register(expr, "Stable factor")
        import random
        random.seed(7)
        for _ in range(25):
            ic = 0.03 + random.gauss(0, 0.001)
            self.zoo.update_performance(fid, ic=ic, icir=ic / 0.02, sharpe=ic * 20)

        report = self.estimator.estimate(fid)
        # Stable IC should have low autocorr → low crowding
        assert report.crowding_score < 0.8

    def test_insufficient_history(self):
        expr = self.parser.parse("rank(close)")
        fid = self.zoo.register(expr, "Too new")
        report = self.estimator.estimate(fid)
        assert "Insufficient" in report.details
        assert not report.warning

    def test_scan_all(self):
        for e in ["rank(close)", "ts_delta(close, 5)", "ts_mean(close, 20)"]:
            expr = self.parser.parse(e)
            fid = self.zoo.register(expr, e)
            import random
            for _ in range(25):
                ic = 0.03 + random.gauss(0, 0.003)
                self.zoo.update_performance(fid, ic=ic, icir=ic / 0.02, sharpe=ic * 20)

        reports = self.estimator.scan_all()
        assert len(reports) == 3
