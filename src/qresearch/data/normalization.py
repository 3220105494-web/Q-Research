"""Normalize raw data to canonical schema."""


import pandas as pd

from qresearch.data.schemas import (
    CANONICAL_DTYPES,
    CURRENT_SCHEMA_VERSION,
    MARKET_TIMEZONE,
    PRIMARY_KEY,
)


def normalize_to_canonical(
    raw: pd.DataFrame,
    market: str,
    frequency: str,
    source: str,
    source_adjustment: str,
    schema_version: str = CURRENT_SCHEMA_VERSION,
) -> pd.DataFrame:
    """Convert raw adapter output to canonical schema.

    Rules:
    - Empty strings → None (never 0)
    - Numeric columns → float64
    - Add metadata columns
    - Sort by primary key
    - Remove duplicate primary keys (keep first)
    """
    df = raw.copy()

    # Ensure primary key columns exist
    for col in PRIMARY_KEY:
        if col not in df.columns:
            raise ValueError(f"Missing primary key column: {col}")

    # Coerce datetime
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")

    # Coerce numeric price columns — empty string → NaN
    for col in [
        "open_raw", "high_raw", "low_raw", "close_raw", "preclose_raw",
        "open_adj", "high_adj", "low_adj", "close_adj",
        "volume", "amount", "turnover_rate", "pct_change",
    ]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # String columns
    for col in ["instrument", "trade_status"]:
        if col in df.columns:
            df[col] = df[col].astype(str).replace({"": None, "nan": None, "None": None})

    # Integer columns
    for col in ["is_st"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    # Boolean tradable — defaults to True, overridden by quality checks
    if "tradable" not in df.columns:
        df["tradable"] = True

    # Metadata
    df["market"] = market
    df["frequency"] = frequency
    df["source"] = source
    df["source_adjustment"] = source_adjustment
    df["schema_version"] = schema_version
    df["ingested_at"] = pd.Timestamp("2024-01-01", tz=MARKET_TIMEZONE)

    if "available_at" not in df.columns:
        df["available_at"] = df["datetime"] + pd.Timedelta(hours=16)

    # Sort and deduplicate
    df = df.sort_values(PRIMARY_KEY).drop_duplicates(subset=PRIMARY_KEY, keep="first")

    # Ensure all canonical columns exist
    for col, dtype in CANONICAL_DTYPES.items():
        if col not in df.columns:
            df[col] = pd.Series(dtype=dtype)

    # Align column order
    df = df[[c for c in CANONICAL_DTYPES if c in df.columns]]

    return df.reset_index(drop=True)
