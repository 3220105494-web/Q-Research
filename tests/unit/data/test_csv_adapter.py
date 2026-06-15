"""Comprehensive LocalCSVAdapter tests."""
from pathlib import Path

import pandas as pd
import pytest

from qresearch.data.adapters.local_csv import LocalCSVAdapter
from qresearch.data.catalog import IngestRequest
from qresearch.data.exceptions import IngestError
from qresearch.data.normalization import normalize_to_canonical

FIXTURES = Path("tests/fixtures")


class TestCSVAdapter:
    def setup_method(self):
        self.adapter = LocalCSVAdapter()

    def _req(self, path_str, **kw):
        return IngestRequest(source="local_csv", path=Path(path_str), **kw)

    def test_utf8(self):
        req = self._req(str(FIXTURES / "normal_utf8.csv"))
        df = self.adapter.load_raw(req)
        assert len(df) == 3

    def test_utf8_bom(self):
        req = self._req(str(FIXTURES / "utf8_bom.csv"))
        df = self.adapter.load_raw(req)
        assert len(df) == 1

    def test_gbk(self):
        req = self._req(str(FIXTURES / "normal_gbk.csv"), encoding="gbk")
        df = self.adapter.load_raw(req)
        assert len(df) == 3

    def test_leading_zeros_preserved(self):
        req = self._req(str(FIXTURES / "normal_utf8.csv"))
        df = self.adapter.load_raw(req)
        assert df["instrument"].iloc[0] == "000001"

    def test_date_parsing(self):
        req = self._req(str(FIXTURES / "normal_utf8.csv"))
        df = self.adapter.load_raw(req)
        assert pd.api.types.is_datetime64_any_dtype(df["datetime"])

    def test_empty_string_to_null(self):
        req = self._req(str(FIXTURES / "empty_strings.csv"))
        df = self.adapter.load_raw(req)
        assert pd.isna(df["close_raw"].iloc[0]) or pd.isna(df["volume"].iloc[1])

    def test_invalid_numeric_to_null(self):
        req = self._req(str(FIXTURES / "invalid_numeric.csv"))
        df = self.adapter.load_raw(req)
        assert pd.isna(df["open_raw"].iloc[0])

    def test_missing_required_column(self):
        req = self._req(str(FIXTURES / "missing_col.csv"))
        with pytest.raises(IngestError):
            self.adapter.load_raw(req)

    def test_duplicate_keys_in_raw(self):
        req = self._req(str(FIXTURES / "dup_keys.csv"))
        df = self.adapter.load_raw(req)
        assert df.duplicated(subset=["instrument", "datetime"]).any()

    def test_raw_price_declared(self):
        req = self._req(str(FIXTURES / "normal_utf8.csv"), price_adjustment="raw")
        df = self.adapter.load_raw(req)
        assert df["source_adjustment"].iloc[0] == "raw"

    def test_adjusted_price_declared(self):
        req = self._req(str(FIXTURES / "adjusted_price.csv"), price_adjustment="adjusted")
        df = self.adapter.load_raw(req)
        assert df["source_adjustment"].iloc[0] == "adjusted"

    def test_file_not_found(self):
        with pytest.raises(IngestError):
            self.adapter.load_raw(self._req("nonexistent.csv"))

    def test_empty_file(self):
        with pytest.raises(IngestError):
            self.adapter.load_raw(self._req(str(FIXTURES / "empty.csv")))

    def test_header_only(self):
        with pytest.raises(IngestError):
            self.adapter.load_raw(self._req(str(FIXTURES / "header_only.csv")))

    def test_raw_close_not_copied_to_adj(self):
        req = self._req(str(FIXTURES / "normal_utf8.csv"), price_adjustment="raw")
        raw = self.adapter.load_raw(req)
        norm = normalize_to_canonical(raw, "CN", "1d", "local_csv", "raw")
        assert norm["close_raw"].notna().all()
        assert norm["close_adj"].isna().all()
