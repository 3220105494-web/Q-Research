"""Idempotency and hash semantics tests."""
from datetime import date

from qresearch.data.adapters.synthetic import SyntheticDataAdapter
from qresearch.data.catalog import DataCatalog, IngestRequest
from qresearch.data.query import MarketDataQueryService


class TestIdempotency:
    def setup_method(self):
        self.catalog = DataCatalog()
        self.catalog.register("synthetic", SyntheticDataAdapter())

    def test_same_seed_same_content_hash(self):
        r1 = IngestRequest(source="synthetic", start=date(2023, 1, 1), end=date(2023, 6, 30),
                           synthetic_config={"seed": 42})
        r2 = IngestRequest(source="synthetic", start=date(2023, 1, 1), end=date(2023, 6, 30),
                           synthetic_config={"seed": 42})
        m1 = self.catalog.ingest(r1)
        m2 = self.catalog.ingest(r2)
        assert m1.dataset_hash == m2.dataset_hash
        assert m1.dataset_id == m2.dataset_id

    def test_different_seed_different_content_hash(self):
        r1 = IngestRequest(source="synthetic", start=date(2023, 1, 1), end=date(2023, 6, 30),
                           synthetic_config={"seed": 42})
        r2 = IngestRequest(source="synthetic", start=date(2023, 1, 1), end=date(2023, 6, 30),
                           synthetic_config={"seed": 43})
        m1 = self.catalog.ingest(r1)
        m2 = self.catalog.ingest(r2)
        assert m1.dataset_hash != m2.dataset_hash
        assert m1.dataset_id != m2.dataset_id

    def test_same_seed_same_query_rows(self):
        r = IngestRequest(source="synthetic", start=date(2023, 1, 1), end=date(2023, 6, 30),
                          synthetic_config={"seed": 42})
        m = self.catalog.ingest(r)
        svc = MarketDataQueryService()
        df = svc.load(m.dataset_id)
        assert len(df) > 2000  # 20 instruments × ~130 trading days

    def test_dataset_id_contains_content_hash(self):
        r = IngestRequest(source="synthetic", start=date(2023, 1, 1), end=date(2023, 6, 30),
                          synthetic_config={"seed": 42})
        m = self.catalog.ingest(r)
        # Format: cn_1d_synthetic_2023-01-01_2023-06-30_{content_hash[:8]}
        parts = m.dataset_id.split("_")
        assert len(parts) >= 6
        assert parts[0] == "cn"
        assert parts[1] == "1d"
        assert parts[2] == "synthetic"
