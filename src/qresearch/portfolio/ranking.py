"""Cross-sectional ranking per signal date."""
import numpy as np
import pandas as pd


def rank_by_factor(factor_df: pd.DataFrame, direction: str = "positive") -> pd.DataFrame:
    """Rank stocks each day by factor value. NaN excluded. Ties handled with average."""
    result = factor_df.copy()
    result["rank"] = np.nan
    result["percentile_rank"] = np.nan

    for dt, grp in result.groupby("datetime"):
        valid = grp[grp["factor_value"].notna()]
        if len(valid) == 0:
            continue
        ascending = direction == "negative"  # negative direction = lowest first
        ranks = valid["factor_value"].rank(ascending=ascending, method="average")
        pct = valid["factor_value"].rank(ascending=ascending, method="average", pct=True)
        result.loc[valid.index, "rank"] = ranks
        result.loc[valid.index, "percentile_rank"] = pct

    return result
