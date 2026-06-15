"""Tests for data normalization."""
from datetime import date

import pandas as pd

from qresearch.data.adapters.synthetic import SyntheticDataAdapter
from qresearch.data.catalog import IngestRequest
from qresearch.data.normalization import normalize_to_canonical
from qresearch.data.schemas import PRIMARY_KEY


class TestNormalization:
    def test_empty_string_to_null(self):
        df = pd.DataFrame({"instrument": ["A"], "datetime": [pd.Timestamp("2023-01-01")],
                            "open_raw": [""], "volume": [""]})
        norm = normalize_to_canonical(df, "CN", "1d", "test", "raw")
        assert pd.isna(norm["open_raw"].iloc[0])
        assert pd.isna(norm["volume"].iloc[0])

    def test_primary_key_dedup(self):
        df = pd.DataFrame({"instrument": ["A", "A"], "datetime": [pd.Timestamp("2023-01-01")] * 2,
                            "close_raw": [10.0, 20.0]})
        norm = normalize_to_canonical(df, "CN", "1d", "test", "raw")
        assert len(norm) == 1

    def test_missing_primary_key_raises(self):
        df = pd.DataFrame({"x": [1]})
        import pytest
        with pytest.raises(ValueError):
            normalize_to_canonical(df, "CN", "1d", "test", "raw")

    def test_synthetic_normalizes(self):
        req = IngestRequest(source="synthetic", start=date(2023, 1, 1), end=date(2023, 6, 30))
        adapter = SyntheticDataAdapter()
        raw = adapter.load_raw(req)
        norm = normalize_to_canonical(raw, "CN", "1d", "synthetic", "raw")
        assert len(norm) > 0
        for col in PRIMARY_KEY:
            assert col in norm.columns
        assert norm["market"].iloc[0] == "CN"
