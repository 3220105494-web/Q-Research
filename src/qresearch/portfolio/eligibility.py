"""Signal-date eligibility filtering — only uses data known at signal time."""
import pandas as pd


def check_eligibility(
    factor_df: pd.DataFrame,
    min_assets: int = 20,
    instruments: list[str] | None = None,
) -> pd.DataFrame:
    """Add eligibility flags to factor DataFrame.

    Uses only: factor_value, instrument, datetime (signal date).
    Does NOT use: future prices, future volume, future trade status.
    """
    result = factor_df.copy()
    result["eligible"] = True
    result["exclusion_reason"] = ""

    # Missing factor value
    missing = result["factor_value"].isna()
    result.loc[missing, "eligible"] = False
    result.loc[missing, "exclusion_reason"] = "MISSING_FACTOR"

    # Not in universe
    if instruments:
        not_in = ~result["instrument"].isin(instruments)
        result.loc[not_in & result["eligible"], "eligible"] = False
        result.loc[not_in & (result["exclusion_reason"] == ""), "exclusion_reason"] = "NOT_IN_UNIVERSE"

    # Per-date: check minimum eligible count
    for dt, grp in result.groupby("datetime"):
        eligible_count = grp["eligible"].sum()
        if eligible_count < min_assets:
            result.loc[result["datetime"] == dt, "eligible"] = False
            result.loc[result["datetime"] == dt, "exclusion_reason"] = "INSUFFICIENT_SIGNAL_DATA"

    return result
