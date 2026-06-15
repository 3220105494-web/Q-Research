"""Local CSV adapter."""

import logging

import pandas as pd

from qresearch.data.catalog import IngestRequest
from qresearch.data.exceptions import IngestError

logger = logging.getLogger(__name__)


class LocalCSVAdapter:
    source_name = "local_csv"

    def load_raw(self, request: IngestRequest) -> pd.DataFrame:
        if not request.path or not request.path.exists():
            raise IngestError(f"CSV file not found: {request.path}")

        encodings = [request.encoding] if request.encoding != "auto" else ["utf-8", "gbk"]
        df = None
        last_err = None
        for enc in encodings:
            try:
                df = pd.read_csv(request.path, encoding=enc, dtype=str, keep_default_na=False)
                break
            except (UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as e:
                last_err = e
                continue

        if df is None:
            raise IngestError(f"Failed to read CSV: {last_err}")
        if len(df) == 0:
            raise IngestError("CSV file contains no data rows")

        # Apply column mapping
        if request.column_mapping:
            df = df.rename(columns=request.column_mapping)

        # Check required columns
        required = ["instrument", "datetime"]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise IngestError(f"Missing required columns after mapping: {missing}")

        # Convert types — instrument stays string, datetime parsed, others numeric
        df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
        for col in df.columns:
            if col not in ["instrument", "datetime"]:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        # Empty string → NaN
        df = df.replace({"": None, "nan": None, "NaN": None})

        # Set source metadata
        df["source"] = "local_csv"
        df["source_adjustment"] = request.price_adjustment

        return df
