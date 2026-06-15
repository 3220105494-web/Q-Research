"""Canonical data schema for Q-Research.

All adapters must normalize to this schema.
"""


import pandas as pd

# Columns that constitute the primary key
PRIMARY_KEY = ["instrument", "datetime"]

# Price fields (raw — as reported by exchange/vendor)
RAW_PRICE_COLUMNS = [
    "open_raw",
    "high_raw",
    "low_raw",
    "close_raw",
    "preclose_raw",
]

# Price fields (adjusted — after corporate action adjustments)
ADJ_PRICE_COLUMNS = [
    "open_adj",
    "high_adj",
    "low_adj",
    "close_adj",
]

# Volume and turnover
VOLUME_COLUMNS = [
    "volume",
    "amount",
    "turnover_rate",
    "pct_change",
]

# Tradability flags
TRADABILITY_COLUMNS = [
    "trade_status",
    "is_st",
    "tradable",
]

# Metadata columns
META_COLUMNS = [
    "market",
    "frequency",
    "source",
    "source_adjustment",
    "available_at",
    "ingested_at",
    "schema_version",
]

# Complete canonical schema
CANONICAL_COLUMNS = (
    PRIMARY_KEY
    + RAW_PRICE_COLUMNS
    + ADJ_PRICE_COLUMNS
    + VOLUME_COLUMNS
    + TRADABILITY_COLUMNS
    + META_COLUMNS
)

CANONICAL_DTYPES = {
    "instrument": "string",
    "datetime": "datetime64[ns]",
    "market": "string",
    "frequency": "string",
    "open_raw": "float64",
    "high_raw": "float64",
    "low_raw": "float64",
    "close_raw": "float64",
    "preclose_raw": "float64",
    "open_adj": "float64",
    "high_adj": "float64",
    "low_adj": "float64",
    "close_adj": "float64",
    "volume": "float64",
    "amount": "float64",
    "turnover_rate": "float64",
    "pct_change": "float64",
    "trade_status": "string",
    "is_st": "int64",
    "tradable": "bool",
    "source": "string",
    "source_adjustment": "string",
    "available_at": "datetime64[ns]",
    "ingested_at": "datetime64[ns]",
    "schema_version": "string",
}

CURRENT_SCHEMA_VERSION = "1.0.0"

# A-share timezone
MARKET_TIMEZONE = "Asia/Shanghai"


def make_empty_canonical() -> pd.DataFrame:
    """Create an empty DataFrame with canonical columns and types."""
    df = pd.DataFrame({col: pd.Series(dtype=dt) for col, dt in CANONICAL_DTYPES.items()})
    return df


def validate_columns_present(df: pd.DataFrame, required: list[str]) -> list[str]:
    """Return list of missing required columns."""
    return [c for c in required if c not in df.columns]
