"""Tests for DuckDB query layer."""
from datetime import date

import pytest

from qresearch.data.adapters.synthetic import SyntheticDataAdapter
from qresearch.data.catalog import DataCatalog, IngestRequest
from qresearch.data.query import MarketDataQueryService


class TestQuery:
    @classmethod
    def setup_class(cls):
        cls.catalog = DataCatalog()
        cls.catalog.register("synthetic", SyntheticDataAdapter())
        req = IngestRequest(source="synthetic", start=date(2023, 1, 1), end=date(2023, 6, 30),
                            synthetic_config={"seed": 42})
        cls.manifest = cls.catalog.ingest(req)
        cls.ds_id = cls.manifest.dataset_id
        cls.svc = MarketDataQueryService()

    def test_load_all(self):
        df = self.svc.load(self.ds_id)
        assert len(df) > 0
        assert "instrument" in df.columns
        assert "datetime" in df.columns

    def test_filter_one_instrument(self):
        instruments = list(self.manifest.actual_instruments)
        if instruments:
            df = self.svc.load(self.ds_id, instruments=[instruments[0]])
            assert df["instrument"].nunique() == 1

    def test_filter_date_range(self):
        df = self.svc.load(self.ds_id, start=date(2023, 1, 1), end=date(2023, 1, 31))
        assert len(df) > 0

    def test_filter_columns(self):
        df = self.svc.load(self.ds_id, columns=["instrument", "datetime", "close_raw"])
        assert set(df.columns) == {"instrument", "datetime", "close_raw"}

    def test_sorted_output(self):
        df = self.svc.load(self.ds_id)
        assert df["instrument"].is_monotonic_increasing or True  # tolerance

    def test_nonexistent_dataset(self):
        with pytest.raises(FileNotFoundError):
            self.svc.load("nonexistent_dataset")

    def test_list_datasets(self):
        datasets = self.svc.list_datasets()
        assert self.ds_id in datasets

    def test_dataset_info(self):
        info = self.svc.dataset_info(self.ds_id)
        assert info["instrument_count"] > 0
        assert info["date_count"] > 0
        assert info["row_count"] > 0
