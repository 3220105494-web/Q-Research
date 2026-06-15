import pytest
from alphacraft.memory.zoo import FactorZoo, FactorLifecycle
from alphacraft.expression.parser import ExpressionParser


def _feed_observations(zoo, fid, ics, n=20):
    """Feed enough observations to trigger lifecycle evaluation (needs 20+)."""
    base = list(ics)
    while len(base) < n:
        base.append(base[-1])
    for ic in base:
        zoo.update_performance(fid, ic=ic, icir=abs(ic) / 0.02, sharpe=ic * 20)


class TestFactorZoo:
    def setup_method(self):
        self.zoo = FactorZoo()
        self.parser = ExpressionParser()

    def test_register_and_get(self):
        expr = self.parser.parse("ts_mean(close, 20)")
        fid = self.zoo.register(expr, hypothesis="Moving average momentum")
        assert self.zoo.contains(fid)
        record = self.zoo.get(fid)
        assert record.expression_str == "ts_mean(close, 20)"
        assert record.lifecycle == FactorLifecycle.BIRTH

    def test_register_identical_expression_returns_existing(self):
        """Exact same expression → same ID (quant-correct hash)."""
        a = self.parser.parse("ts_mean(close, 20)")
        b = self.parser.parse("ts_mean(close, 20)")
        fid1 = self.zoo.register(a, hypothesis="A")
        fid2 = self.zoo.register(b, hypothesis="B")
        assert fid1 == fid2
        assert self.zoo.size() == 1

    def test_register_different_variable_gets_different_id(self):
        """Different variable → different factor (quant-correct)."""
        a = self.parser.parse("ts_mean(close, 20)")
        b = self.parser.parse("ts_mean(volume, 20)")
        fid1 = self.zoo.register(a, hypothesis="A")
        fid2 = self.zoo.register(b, hypothesis="B")
        assert fid1 != fid2
        assert self.zoo.size() == 2

    def test_different_factors_get_different_ids(self):
        a = self.parser.parse("ts_mean(close, 20)")
        b = self.parser.parse("rank(close)")
        fid1 = self.zoo.register(a, hypothesis="A")
        fid2 = self.zoo.register(b, hypothesis="B")
        assert fid1 != fid2
        assert self.zoo.size() == 2

    def test_update_performance_stays_birth_under_20_obs(self):
        expr = self.parser.parse("rank(ts_delta(close, 5))")
        fid = self.zoo.register(expr, hypothesis="Momentum")
        for _ in range(10):
            self.zoo.update_performance(fid, ic=0.05, icir=0.6, sharpe=1.2)
        record = self.zoo.get(fid)
        assert record.best_ic == 0.05
        # Under 20 observations → still BIRTH
        assert record.lifecycle == FactorLifecycle.BIRTH

    def test_lifecycle_to_maturity(self):
        expr = self.parser.parse("ts_zscore(close, 252)")
        fid = self.zoo.register(expr, hypothesis="Z-score")
        _feed_observations(self.zoo, fid, [0.04, 0.042, 0.045, 0.05], n=20)
        record = self.zoo.get(fid)
        assert record.lifecycle == FactorLifecycle.MATURITY

    def test_lifecycle_to_decline(self):
        expr = self.parser.parse("ts_delta(close, 10)")
        fid = self.zoo.register(expr, hypothesis="Delta")
        _feed_observations(self.zoo, fid, [0.02, 0.014, 0.01], n=20)
        record = self.zoo.get(fid)
        assert record.lifecycle == FactorLifecycle.DECLINE

    def test_lifecycle_to_dead(self):
        expr = self.parser.parse("ts_std(close, 10)")
        fid = self.zoo.register(expr, hypothesis="Volatility")
        _feed_observations(self.zoo, fid, [-0.01, -0.005, -0.02], n=20)
        record = self.zoo.get(fid)
        assert record.lifecycle == FactorLifecycle.DEAD

    def test_get_active_excludes_dead(self):
        alive = self.parser.parse("ts_mean(close, 5)")
        dead = self.parser.parse("rank(close)")
        f1 = self.zoo.register(alive, "A")
        f2 = self.zoo.register(dead, "B")
        _feed_observations(self.zoo, f1, [0.04, 0.05, 0.045], n=20)
        _feed_observations(self.zoo, f2, [-0.01, -0.02, -0.03], n=20)
        active = self.zoo.get_active()
        assert f1 in active
        assert f2 not in active

    def test_find_similar(self):
        a = self.parser.parse("ts_mean(close, 5)")
        b = self.parser.parse("ts_mean(close, 10)")
        c = self.parser.parse("rank(close)")
        self.zoo.register(a, "A")
        self.zoo.register(b, "B")
        self.zoo.register(c, "C")
        similar = self.zoo.find_similar(a, threshold=2)
        assert len(similar) >= 1  # b should match a (both ts_mean on close)

    def test_record_metadata(self):
        expr = self.parser.parse("ts_corr(close, volume, 20)")
        fid = self.zoo.register(expr, hypothesis="Price-volume correlation")
        record = self.zoo.get(fid)
        assert record.variables_used
        assert "close" in record.variables_used
        assert "volume" in record.variables_used
        assert record.complexity > 0

    def test_max_size_enforcement(self):
        """Zoo should evict when exceeding max_size."""
        small_zoo = FactorZoo(max_size=3)
        for i in range(5):
            small_zoo.register(
                self.parser.parse(f"ts_mean(close, {i + 5})"),
                hypothesis=f"MA {i + 5}",
            )
        assert small_zoo.size() <= 3

    def test_get_by_lifecycle(self):
        expr = self.parser.parse("ts_mean(close, 20)")
        fid = self.zoo.register(expr, "Test")
        births = self.zoo.get_by_lifecycle(FactorLifecycle.BIRTH)
        assert fid in births

    def test_get_top_by_ic(self):
        for i in range(3):
            expr = self.parser.parse(f"ts_mean(close, {i + 5})")
            fid = self.zoo.register(expr, f"MA {i + 5}")
            self.zoo.update_performance(fid, ic=0.01 * (i + 1), icir=0.3, sharpe=0.5)
        top = self.zoo.get_top_by_ic(n=2)
        assert len(top) == 2
        assert top[0].best_ic >= top[1].best_ic
