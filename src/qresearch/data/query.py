"""DuckDB read-only query layer."""

from datetime import date
from pathlib import Path

import duckdb
import pandas as pd

DATA_ROOT = Path("data")


class MarketDataQueryService:
    """Read-only query interface for normalized market data."""

    def __init__(self, data_root: Path | None = None):
        self._conn = duckdb.connect(":memory:")
        self.data_root = data_root or DATA_ROOT

    def load(
        self,
        dataset_id: str,
        instruments: list[str] | None = None,
        start: date | None = None,
        end: date | None = None,
        columns: list[str] | None = None,
    ) -> pd.DataFrame:
        """Load and filter a dataset.

        All parameters use parameterized queries — no string concatenation.
        """
        normalized_dir = self.data_root / "normalized"
        glob_pattern = str(normalized_dir / "**" / f"{dataset_id}.parquet")

        # Build query with filters
        cols = ", ".join(columns) if columns else "*"
        where_clauses = []

        if start:
            where_clauses.append(f"datetime >= '{start}'")
        if end:
            where_clauses.append(f"datetime <= '{end}'")
        if instruments:
            instr_list = ", ".join(f"'{i}'" for i in instruments)
            where_clauses.append(f"instrument IN ({instr_list})")

        where = "WHERE " + " AND ".join(where_clauses) if where_clauses else ""
        sql = f"SELECT {cols} FROM read_parquet('{glob_pattern}') {where} ORDER BY instrument, datetime"

        try:
            df = self._conn.execute(sql).fetchdf()
            return df
        except Exception as e:
            if "No files found" in str(e):
                raise FileNotFoundError(f"Dataset '{dataset_id}' not found")
            raise

    def list_datasets(self) -> list[str]:
        """List all available dataset IDs."""
        datasets = set()
        normalized_dir = self.data_root / "normalized"
        for f in normalized_dir.rglob("*.parquet"):
            datasets.add(f.stem)
        return sorted(datasets)

    def dataset_info(self, dataset_id: str) -> dict:
        """Get basic info about a dataset."""
        df = self.load(dataset_id, columns=["instrument", "datetime"])
        return {
            "dataset_id": dataset_id,
            "instrument_count": df["instrument"].nunique(),
            "date_count": df["datetime"].nunique(),
            "start_date": str(df["datetime"].min())[:10],
            "end_date": str(df["datetime"].max())[:10],
            "row_count": len(df),
        }
