"""Daily cross-sectional IC/RankIC computation."""
import math

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def compute_daily_ic(aligned: pd.DataFrame, min_assets: int = 20) -> pd.DataFrame:
    """Compute daily Pearson IC and Spearman RankIC.

    Each date: pair-wise valid filter, then compute correlation.
    Constant factor/label → NaN. Insufficient assets → NaN.
    """
    valid = aligned[aligned["evaluation_valid"]].copy()
    if len(valid) == 0:
        return pd.DataFrame(columns=["datetime", "n_assets", "pearson_ic", "rank_ic", "status"])

    results = []
    for dt, grp in valid.groupby("datetime"):
        n = len(grp)
        fv = grp["factor_value"].values.astype(float)
        fr = grp["forward_return"].values.astype(float)
        mask = ~(np.isnan(fv) | np.isnan(fr))
        fv = fv[mask]; fr = fr[mask]
        entry = {"datetime": dt, "n_assets": len(fv)}

        if len(fv) < min_assets:
            entry["pearson_ic"] = None; entry["rank_ic"] = None
            entry["status"] = "INSUFFICIENT_ASSETS"
        else:
            fv_std = np.std(fv); fr_std = np.std(fr)
            if fv_std == 0 or fr_std == 0:
                entry["pearson_ic"] = None
                entry["status"] = "CONSTANT_INPUT"
            else:
                entry["pearson_ic"] = float(np.corrcoef(fv, fr)[0, 1])
            try:
                entry["rank_ic"] = float(spearmanr(fv, fr).correlation) if len(fv) >= 3 else None
            except Exception:
                entry["rank_ic"] = None
        results.append(entry)

    return pd.DataFrame(results).sort_values("datetime").reset_index(drop=True)


def summarize_ic(daily: pd.DataFrame, ic_col: str = "pearson_ic") -> dict:
    """Compute summary statistics for an IC series."""
    valid = daily[daily[ic_col].notna()][ic_col].values
    n = len(valid)
    if n < 2:
        return {"valid_date_count": n, "mean": None, "std": None, "icir": None}
    mean_v = float(np.mean(valid))
    std_v = float(np.std(valid, ddof=1))
    icir = mean_v / std_v if std_v > 0 else None
    return {
        "valid_date_count": n,
        "total_date_count": len(daily),
        "mean": round(mean_v, 6),
        "std": round(std_v, 6),
        "min": round(float(np.min(valid)), 6),
        "max": round(float(np.max(valid)), 6),
        "positive_ratio": round(float((valid > 0).mean()), 4),
        "icir_daily": round(icir, 4) if icir else None,
        "icir_annualized": round(icir * math.sqrt(252), 4) if icir else None,
    }
