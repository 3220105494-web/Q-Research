"""Factor rank turnover — NOT portfolio turnover. Diagnostic only."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def compute_rank_turnover(factor_df: pd.DataFrame, min_common: int = 20) -> pd.DataFrame:
    """Mean absolute change in percentile rank between consecutive valid dates."""
    fv = factor_df.pivot_table(index="datetime", columns="instrument", values="factor_value")
    dates = sorted(fv.index)
    results = []
    for i in range(1, len(dates)):
        prev = fv.iloc[i - 1]; curr = fv.iloc[i]
        common = prev.notna() & curr.notna()
        if common.sum() < min_common:
            continue
        p_prev = prev[common].rank(pct=True, method="average")
        p_curr = curr[common].rank(pct=True, method="average")
        turnover = float(np.mean(np.abs(p_curr.values - p_prev.values)))
        autocorr = float(spearmanr(p_prev.values, p_curr.values).correlation) if common.sum() >= 3 else None
        results.append({
            "datetime": dates[i],
            "common_asset_count": int(common.sum()),
            "rank_turnover": round(turnover, 6),
            "rank_autocorrelation": round(autocorr, 6) if autocorr else None,
        })
    return pd.DataFrame(results)
