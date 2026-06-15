"""Market data adapter protocol."""
from typing import Protocol, runtime_checkable

import pandas as pd

from qresearch.domain.models import DataQualityReport, DatasetManifest


@runtime_checkable
class MarketDataAdapter(Protocol):
    """Protocol for market data adapters."""

    @property
    def source_name(self) -> str:
        ...

    def ingest(self, request: "IngestRequest") -> DatasetManifest:
        ...

    def load_raw(self, request: "DataQuery") -> pd.DataFrame:
        ...

    def normalize(self, raw: pd.DataFrame) -> pd.DataFrame:
        ...

    def validate(self, data: pd.DataFrame) -> DataQualityReport:
        ...


# Forward references — defined in catalog.py
class IngestRequest:
    """Placeholder — actual definition in catalog.py."""
    pass


class DataQuery:
    """Placeholder — actual definition in catalog.py."""
    pass
