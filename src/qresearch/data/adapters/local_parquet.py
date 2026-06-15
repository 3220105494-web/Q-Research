"""Local Parquet adapter."""

import logging

import pandas as pd

from qresearch.data.catalog import IngestRequest
from qresearch.data.exceptions import IngestError

logger = logging.getLogger(__name__)


class LocalParquetAdapter:
    source_name = "local_parquet"

    def load_raw(self, request: IngestRequest) -> pd.DataFrame:
        if not request.path or not request.path.exists():
            raise IngestError(f"Parquet path not found: {request.path}")

        # Handle directory vs single file
        if request.path.is_dir():
            dfs = []
            for f in request.path.rglob("*.parquet"):
                dfs.append(pd.read_parquet(f))
            if not dfs:
                raise IngestError(f"No parquet files found in {request.path}")
            df = pd.concat(dfs, ignore_index=True)
        else:
            df = pd.read_parquet(request.path)

        # Apply column mapping
        if request.column_mapping:
            df = df.rename(columns=request.column_mapping)

        # Check required columns
        required = ["instrument", "datetime"]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise IngestError(f"Missing required columns: {missing}")

        # Apply date filter
        if request.start:
            df["datetime"] = pd.to_datetime(df["datetime"])
            df = df[df["datetime"] >= pd.Timestamp(request.start)]
        if request.end:
            df["datetime"] = pd.to_datetime(df["datetime"])
            df = df[df["datetime"] <= pd.Timestamp(request.end)]

        # Apply instrument filter
        if request.instruments:
            df = df[df["instrument"].isin(request.instruments)]

        df["source"] = "local_parquet"
        df["source_adjustment"] = request.price_adjustment

        return df
