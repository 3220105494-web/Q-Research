"""Tests for synthetic data adapter."""
from datetime import date

import pandas as pd

from qresearch.data.adapters.synthetic import SyntheticDataAdapter
from qresearch.data.catalog import IngestRequest


class TestSyntheticAdapter:
    def setup_method(self):
        self.adapter = SyntheticDataAdapter()

    def test_basic_generation(self):
        req = IngestRequest(source="synthetic", start=date(2023, 1, 1), end=date(2023, 6, 30))
        df = self.adapter.load_raw(req)
        assert len(df) > 0
        assert "instrument" in df.columns
        assert "datetime" in df.columns
        assert "close_raw" in df.columns

    def test_deterministic(self):
        req = IngestRequest(source="synthetic", start=date(2023, 1, 1), end=date(2023, 6, 30))
        d1 = self.adapter.load_raw(req)
        d2 = self.adapter.load_raw(req)
        assert d1.equals(d2)

    def test_different_seed_different(self):
        req1 = IngestRequest(source="synthetic", start=date(2023, 1, 1), end=date(2023, 6, 30),
                             synthetic_config={"seed": 42})
        req2 = IngestRequest(source="synthetic", start=date(2023, 1, 1), end=date(2023, 6, 30),
                             synthetic_config={"seed": 99})
        d1 = self.adapter.load_raw(req1)
        d2 = self.adapter.load_raw(req2)
        assert not d1.equals(d2)

    def test_synthetic_marked(self):
        req = IngestRequest(source="synthetic", start=date(2023, 1, 1), end=date(2023, 6, 30))
        df = self.adapter.load_raw(req)
        assert "synthetic" in str(df["source"].iloc[0])

    def test_anomaly_negative_price(self):
        req = IngestRequest(source="synthetic", start=date(2023, 1, 1), end=date(2023, 1, 31),
                            synthetic_config={"include_anomalies": True,
                                              "anomaly_config": {"negative_price": True}})
        df = self.adapter.load_raw(req)
        assert (df["close_raw"] < 0).any()

    def test_anomaly_negative_volume(self):
        req = IngestRequest(source="synthetic", start=date(2023, 1, 1), end=date(2023, 1, 31),
                            synthetic_config={"include_anomalies": True,
                                              "anomaly_config": {"negative_volume": True}})
        df = self.adapter.load_raw(req)
        assert (df["volume"] < 0).any()

    def test_anomaly_high_lt_low(self):
        req = IngestRequest(source="synthetic", start=date(2023, 1, 1), end=date(2023, 1, 31),
                            synthetic_config={"include_anomalies": True,
                                              "anomaly_config": {"high_lt_low": True}})
        df = self.adapter.load_raw(req)
        assert (df["high_raw"] < df["low_raw"]).any()

    def test_anomaly_missing_price(self):
        req = IngestRequest(source="synthetic", start=date(2023, 1, 1), end=date(2023, 1, 31),
                            synthetic_config={"include_anomalies": True,
                                              "anomaly_config": {"missing_price": True}})
        df = self.adapter.load_raw(req)
        assert df["close_raw"].isna().any()

    def test_anomaly_duplicate_keys(self):
        req = IngestRequest(source="synthetic", start=date(2023, 1, 1), end=date(2023, 1, 31),
                            synthetic_config={"include_anomalies": True,
                                              "anomaly_config": {"duplicate_keys": True}})
        df = self.adapter.load_raw(req)
        dup = df.duplicated(subset=["instrument", "datetime"], keep=False)
        assert dup.any()

    def test_anomaly_future_timestamp(self):
        req = IngestRequest(source="synthetic", start=date(2023, 1, 1), end=date(2023, 1, 31),
                            synthetic_config={"include_anomalies": True,
                                              "anomaly_config": {"future_timestamp": True}})
        df = self.adapter.load_raw(req)
        max_date = df["datetime"].max()
        assert max_date > pd.Timestamp(req.end)
