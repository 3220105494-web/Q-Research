"""Integration tests: adapter → normalize → quality → storage → manifest → query."""
import shutil
from datetime import date
from pathlib import Path

import pandas as pd

from qresearch.data.adapters.local_csv import LocalCSVAdapter
from qresearch.data.catalog import DataCatalog, IngestRequest
from qresearch.data.query import MarketDataQueryService

FIXTURES = Path("tests/fixtures")


def _cleanup():
    for d in ["data/normalized", "data/manifests", "data/quality_reports", "data/raw"]:
        p = Path(d)
        if p.exists():
            shutil.rmtree(p, ignore_errors=True)


class TestCSVIntegration:
    def test_csv_full_pipeline(self):
        _cleanup()
        catalog = DataCatalog()
        catalog.register("local_csv", LocalCSVAdapter())
        req = IngestRequest(
            source="local_csv", path=FIXTURES / "normal_utf8.csv",
            column_mapping={"code": "instrument", "date": "datetime"},
            start=date(2023, 1, 1), end=date(2023, 12, 31),
        )
        m = catalog.ingest(req)
        assert m.row_count == 3
        assert m.instrument_count == 2
        assert m.start_date == "2023-01-03"
        assert m.dataset_hash

        svc = MarketDataQueryService()
        df = svc.load(m.dataset_id)
        assert len(df) == 3
        _cleanup()

    def test_csv_quality_reports_missing_adj(self):
        _cleanup()
        catalog = DataCatalog()
        catalog.register("local_csv", LocalCSVAdapter())
        req = IngestRequest(
            source="local_csv", path=FIXTURES / "normal_utf8.csv",
            column_mapping={"code": "instrument", "date": "datetime"},
            start=date(2023, 1, 1), end=date(2023, 12, 31),
        )
        m = catalog.ingest(req)
        # Raw CSV doesn't have adjusted fields → quality should flag this
        assert m.quality_summary["warnings"] > 0
        _cleanup()


class TestParquetIntegration:
    def test_parquet_full_pipeline(self):
        _cleanup()
        tmp = FIXTURES / "parquet_test"
        tmp.mkdir(exist_ok=True)
        df = pd.DataFrame({
            "code": ["000001", "000002"], "date": ["2023-01-03", "2023-01-04"],
            "close": [10.5, 21.0], "volume": [1e6, 2e6],
        })
        df.to_parquet(tmp / "test.parquet", index=False)

        from qresearch.data.adapters.local_parquet import LocalParquetAdapter
        catalog = DataCatalog()
        catalog.register("local_parquet", LocalParquetAdapter())
        req = IngestRequest(
            source="local_parquet", path=tmp,
            column_mapping={"code": "instrument", "date": "datetime"},
            start=date(2023, 1, 1), end=date(2023, 12, 31),
        )
        m = catalog.ingest(req)
        assert m.row_count == 2
        assert m.dataset_hash
        shutil.rmtree(tmp, ignore_errors=True)
        _cleanup()
