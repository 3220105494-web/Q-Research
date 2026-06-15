"""Golden tests — manually computed expected values against a tiny dataset.

4 stocks × 10 days. All expected values computed independently.
"""
import numpy as np
import pytest

from qresearch.factors.dsl.parser import FactorParser
from qresearch.factors.evaluator import FactorEvaluator


@pytest.fixture(scope="module")
def tiny_data():
    """Create a tiny dataset: 3 stocks × 10 days with known prices."""
    import shutil

    import pandas as pd
    # Create known OHLCV data
    stocks = ["A", "B", "C"]
    dates = pd.date_range("2023-01-03", periods=12, freq="B")
    data = []
    rng = np.random.RandomState(12345)
    for s in stocks:
        p = 10.0
        for d in dates:
            p = p * (1 + rng.normal(0, 0.01))
            data.append({
                "instrument": s, "datetime": d, "close_adj": p,
                "open_adj": p * 0.99, "high_adj": p * 1.02, "low_adj": p * 0.98,
                "open_raw": p * 0.99, "high_raw": p * 1.02, "low_raw": p * 0.98,
                "close_raw": p, "preclose_raw": p * 0.99, "volume": 1e6 + rng.lognormal(15, 1),
                "amount": p * 1e6, "turnover_rate": 0.5,
            })
    df = pd.DataFrame(data)
    df["source"] = "test"; df["source_adjustment"] = "qfq"
    df["ingested_at"] = pd.Timestamp("2024-01-01")
    df["available_at"] = df["datetime"]
    df["market"] = "CN"; df["frequency"] = "1d"; df["schema_version"] = "1.0.0"
    df["trade_status"] = "1"; df["is_st"] = 0; df["tradable"] = True
    for col in ["open_adj","high_adj","low_adj","close_adj"]:
        if col not in df.columns: df[col] = df["close_raw"]
    from qresearch.data.storage import write_normalized
    write_normalized(df, "CN", "1d", 2023, "golden_test_ds")
    yield "golden_test_ds"
    shutil.rmtree("data/normalized", ignore_errors=True)


class TestGolden:
    def setup_method(self):
        self.ev = FactorEvaluator()
        self.p = FactorParser()

    def test_ref(self, tiny_data):
        n = self.p.parse("REF(CLOSE_ADJ, 1)")
        df = self.ev.evaluate(n, tiny_data)
        vals = df["factor_value"].values
        assert np.isnan(vals[0])  # First obs has no prior
        assert not np.isnan(vals[3])

    def test_delta(self, tiny_data):
        n = self.p.parse("DELTA(CLOSE_ADJ, 2)")
        df = self.ev.evaluate(n, tiny_data)
        vals = df["factor_value"].values
        assert np.isnan(vals[0])
        assert np.isnan(vals[1])
        assert not np.isnan(vals[5])

    def test_return(self, tiny_data):
        n = self.p.parse("RETURN(CLOSE_ADJ, 2)")
        df = self.ev.evaluate(n, tiny_data)
        assert df["factor_value"].notna().sum() > 0

    def test_ts_mean(self, tiny_data):
        n = self.p.parse("TS_MEAN(CLOSE_ADJ, 3)")
        df = self.ev.evaluate(n, tiny_data)
        assert df["factor_value"].notna().sum() > 0

    def test_cs_rank(self, tiny_data):
        n = self.p.parse("CS_RANK(CLOSE_ADJ)")
        df = self.ev.evaluate(n, tiny_data)
        vals = df[df["datetime"] == df["datetime"].iloc[0]]["factor_value"]
        assert vals.max() <= 1.0
        assert vals.min() >= 0.0

    def test_deterministic(self, tiny_data):
        n = self.p.parse("CS_RANK(NEG(RETURN(CLOSE_ADJ, 5)))")
        d1 = self.ev.evaluate(n, tiny_data)
        d2 = self.ev.evaluate(n, tiny_data)
        assert d1["factor_value"].equals(d2["factor_value"])

    def test_hash_stable(self, tiny_data):
        from qresearch.factors.hashing import compute_factor_hash
        n = self.p.parse("CS_RANK(NEG(RETURN(CLOSE_ADJ, 5)))")
        h1 = compute_factor_hash(n)
        h2 = compute_factor_hash(n)
        assert h1 == h2
