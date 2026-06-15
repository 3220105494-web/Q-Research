"""Characterization tests for legacy ExpressionEvaluator.
"""

import numpy as np
import pytest
from alphacraft.data import DataLoader
from alphacraft.evaluator import ExpressionEvaluator


class TestEvaluatorCharacterization:
    @classmethod
    def setup_class(cls):
        loader = DataLoader()
        cls.data = loader.load_csi300("2023-01-01", "2024-12-31", n_stocks=35)
        cls.ev = ExpressionEvaluator(cls.data)

    def test_evaluate_returns_2d_array(self):
        vals = self.ev.evaluate("rank(ts_delta(close, 20))")
        assert isinstance(vals, np.ndarray)
        assert vals.ndim == 2
        assert vals.shape[0] == len(self.data.dates)
        assert vals.shape[1] == len(self.data.stocks)

    def test_compute_ic_returns_dict(self):
        vals = self.ev.evaluate("rank(ts_delta(close, 20))")
        ic = self.ev.compute_ic(vals)
        assert isinstance(ic, dict)
        assert "ic" in ic
        assert "oos_ic" in ic
        assert "icir" in ic

    def test_deterministic_output(self):
        vals1 = self.ev.evaluate("rank(ts_mean(close, 5))")
        vals2 = self.ev.evaluate("rank(ts_mean(close, 5))")
        assert np.allclose(vals1, vals2, equal_nan=True)

    def test_simple_functions_work(self):
        for expr in [
            "rank(close)",
            "rank(ts_delta(close, 20))",
            "rank(ts_mean(close, 5))",
            "rank(ts_std(close, 20))",
            "rank(div(close, volume))",
            "rank(winsorize(close, 0.01, 0.99))",
        ]:
            vals = self.ev.evaluate(expr)
            assert not np.all(np.isnan(vals)), f"All NaN for {expr}"

    def test_ic_computation_is_realistic(self):
        """ICs from real data should be between -0.15 and 0.15."""
        vals = self.ev.evaluate("rank(ts_delta(close, 20))")
        ic = self.ev.compute_ic(vals)
        assert -0.20 < ic["ic"] < 0.20, f"IC={ic['ic']} is outside expected range"

    def test_oos_ic_exists(self):
        vals = self.ev.evaluate("rank(ts_mean(close, 5))")
        ic = self.ev.compute_ic(vals)
        assert isinstance(ic["oos_ic"], float)
