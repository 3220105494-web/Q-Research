"""Characterization tests for legacy FactorZoo.
"""

import pytest

from alphacraft.expression.parser import ExpressionParser
from alphacraft.memory.zoo import FactorLifecycle, FactorZoo


class TestZooCharacterization:
    def setup_method(self):
        self.zoo = FactorZoo()
        self.parser = ExpressionParser()

    def test_register_returns_id(self):
        node = self.parser.parse("rank(ts_delta(close, 20))")
        fid = self.zoo.register(node, hypothesis="test")
        assert isinstance(fid, str)
        assert len(fid) == 8

    def test_identical_expression_dedup(self):
        a = self.parser.parse("rank(ts_delta(close, 20))")
        b = self.parser.parse("rank(ts_delta(close, 20))")
        assert self.zoo.register(a) == self.zoo.register(b)

    def test_different_expression_different_id(self):
        a = self.parser.parse("rank(ts_delta(close, 20))")
        b = self.parser.parse("rank(ts_mean(close, 5))")
        assert self.zoo.register(a) != self.zoo.register(b)

    def test_lifecycle_transitions(self):
        node = self.parser.parse("rank(ts_delta(close, 20))")
        fid = self.zoo.register(node, hypothesis="test")
        # Feed 22 good observations → maturity
        import random
        random.seed(0)
        for _ in range(25):
            self.zoo.update_performance(fid, ic=0.04 + random.gauss(0, 0.002), icir=0.6, sharpe=1.0)
        assert self.zoo.get(fid).lifecycle == FactorLifecycle.MATURITY

    def test_max_size_enforced(self):
        small = FactorZoo(max_size=3)
        for i in range(5):
            node = self.parser.parse(f"ts_mean(close, {i + 5})")
            small.register(node, f"test {i}")
        assert small.size() <= 3

    def test_get_raises_keyerror(self):
        with pytest.raises(KeyError):
            self.zoo.get("nonexistent")
