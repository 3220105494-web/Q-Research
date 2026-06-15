"""Comprehensive LocalParquetAdapter tests."""
import shutil
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from qresearch.data.adapters.local_parquet import LocalParquetAdapter
from qresearch.data.catalog import IngestRequest
from qresearch.data.exceptions import IngestError
from qresearch.data.normalization import normalize_to_canonical
from qresearch.data.quality import run_all_checks
from qresearch.data.schemas import CANONICAL_COLUMNS


class TestParquetAdapter:
    def setup_method(self):
        self.adapter = LocalParquetAdapter()
        self.tmp = Path("tests/fixtures/parquet_test")
        self.tmp.mkdir(exist_ok=True)

    def teardown_method(self):
        if self.tmp.exists():
            shutil.rmtree(self.tmp, ignore_errors=True)

    def _write_parquet(self, name, df, hive=None):
        if hive:
            p = self.tmp / hive
            p.mkdir(parents=True, exist_ok=True)
            df.to_parquet(p / f"{name}.parquet", index=False)
        else:
            df.to_parquet(self.tmp / f"{name}.parquet", index=False)

    def _req(self, path_str, **kw):
        return IngestRequest(source="local_parquet", path=Path(path_str), **kw)

    def _sample_df(self):
        return pd.DataFrame({
            "code": ["000001", "000002"],
            "date": ["2023-01-03", "2023-01-04"],
            "close": [10.5, 21.0],
            "volume": [1e6, 2e6],
        })

    def test_single_file(self):
        df = self._sample_df()
        self._write_parquet("single", df)
        req = self._req(str(self.tmp / "single.parquet"),
                       column_mapping={"code": "instrument", "date": "datetime"})
        result = self.adapter.load_raw(req)
        assert len(result) == 2

    def test_directory(self):
        df = self._sample_df()
        self._write_parquet("a", df.head(1))
        self._write_parquet("b", df.tail(1))
        req = self._req(str(self.tmp), column_mapping={"code": "instrument", "date": "datetime"})
        result = self.adapter.load_raw(req)
        assert len(result) == 2

    def test_hive_partition(self):
        df1 = self._sample_df()
        df1["date"] = ["2023-01-03", "2023-01-04"]
        df2 = self._sample_df()
        df2["date"] = ["2024-01-03", "2024-01-04"]
        self._write_parquet("d1", df1, hive="market=CN/frequency=1d/year=2023")
        self._write_parquet("d2", df2, hive="market=CN/frequency=1d/year=2024")
        req = self._req(str(self.tmp), start=date(2024, 1, 1), end=date(2024, 12, 31),
                       column_mapping={"code": "instrument", "date": "datetime"})
        result = self.adapter.load_raw(req)
        assert all(pd.Timestamp(d).year == 2024 for d in result["datetime"])

    def test_date_filter(self):
        df = self._sample_df()
        df["date"] = ["2023-01-03", "2023-06-15"]
        self._write_parquet("dates", df)
        req = self._req(str(self.tmp / "dates.parquet"), start=date(2023, 6, 1),
                       column_mapping={"code": "instrument", "date": "datetime"})
        result = self.adapter.load_raw(req)
        assert len(result) == 1

    def test_instrument_filter(self):
        df = self._sample_df()
        self._write_parquet("instr", df)
        req = self._req(str(self.tmp / "instr.parquet"), instruments=["000002"],
                       column_mapping={"code": "instrument", "date": "datetime"})
        result = self.adapter.load_raw(req)
        assert len(result) == 1

    def test_missing_required_column(self):
        df = pd.DataFrame({"x": [1]})
        self._write_parquet("missing", df)
        req = self._req(str(self.tmp / "missing.parquet"))
        with pytest.raises(IngestError):
            self.adapter.load_raw(req)

    def test_nonexistent_path(self):
        req = self._req("nonexistent.parquet")
        with pytest.raises(IngestError):
            self.adapter.load_raw(req)

    def test_empty_directory(self):
        req = self._req(str(self.tmp))
        with pytest.raises(IngestError):
            self.adapter.load_raw(req)

    def test_quality_after_read(self):
        df = self._sample_df()
        self._write_parquet("quality", df)
        req = self._req(str(self.tmp / "quality.parquet"),
                       column_mapping={"code": "instrument", "date": "datetime"})
        raw = self.adapter.load_raw(req)
        norm = normalize_to_canonical(raw, "CN", "1d", "local_parquet", "raw")
        report = run_all_checks(norm, CANONICAL_COLUMNS)
        assert report.total_rows == 2

    def test_duplicate_keys_in_raw(self):
        df = pd.DataFrame({
            "code": ["000001", "000001"],
            "date": ["2023-01-03", "2023-01-03"],
            "close": [10.5, 11.0],
            "volume": [1e6, 1.2e6],
        })
        self._write_parquet("dup", df)
        req = self._req(str(self.tmp / "dup.parquet"),
                       column_mapping={"code": "instrument", "date": "datetime"})
        raw = self.adapter.load_raw(req)
        assert raw.duplicated(subset=["instrument", "datetime"]).any()

    def test_filter_returns_empty(self):
        df = self._sample_df()
        self._write_parquet("empty_f", df)
        req = self._req(str(self.tmp / "empty_f.parquet"),
                       start=date(2025, 1, 1), end=date(2025, 12, 31),
                       column_mapping={"code": "instrument", "date": "datetime"})
        result = self.adapter.load_raw(req)
        assert len(result) == 0
