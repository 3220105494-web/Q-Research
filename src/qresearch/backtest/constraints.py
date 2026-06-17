"""Execution constraints — determines if an order can execute at signal time."""
from dataclasses import dataclass, field

import pandas as pd


@dataclass
class ConstraintResult:
    executable: bool
    reason_codes: list[str] = field(default_factory=list)


def check_entry_constraint(instrument: str, dt: str, market_df: pd.DataFrame) -> ConstraintResult:
    """Check if a stock can be bought at the given datetime."""
    reasons = []
    row = market_df[(market_df["instrument"] == instrument) & (market_df["datetime"] == pd.Timestamp(dt))]
    if len(row) == 0:
        return ConstraintResult(False, ["DATA_NOT_AVAILABLE"])
    row = row.iloc[0]
    price = row.get("open_raw")
    if price is None or pd.isna(price) or price <= 0 or not float(price) > 0:
        reasons.append("INVALID_OPEN_PRICE")
    return ConstraintResult(len(reasons) == 0, reasons)


def check_exit_constraint(instrument: str, dt: str, market_df: pd.DataFrame) -> ConstraintResult:
    """Same as entry but records different context."""
    return check_entry_constraint(instrument, dt, market_df)
