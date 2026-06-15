"""Out-of-sample return stitching from independent test folds."""
import pandas as pd


def stitch_oos(test_returns: list[dict]) -> pd.DataFrame:
    """Chain independent fold test returns into OOS NAV. Dates must be unique and sorted."""
    rows = []
    for tr in test_returns:
        for r in tr.get("daily_returns", []):
            rows.append({"datetime": r["datetime"], "fold_id": r["fold_id"],
                         "net_return": r["net_return"], "candidate_id": r.get("candidate_id", "")})
    df = pd.DataFrame(rows).drop_duplicates(subset=["datetime"]).sort_values("datetime")
    if len(df) == 0:
        return df
    nav = 1.0
    oos_nav = []
    for _, row in df.iterrows():
        nav *= (1 + row["net_return"])
        oos_nav.append(nav)
    df["oos_nav"] = oos_nav
    return df


def compute_oos_metrics(oos_df: pd.DataFrame) -> dict:
    """Compute OOS performance metrics."""
    if len(oos_df) < 2:
        return {"valid_dates": 0}
    import numpy as np
    rets = oos_df["net_return"].values
    n = len(rets)
    cum_ret = oos_df["oos_nav"].iloc[-1] - 1
    ann_ret = (1 + cum_ret) ** (252 / n) - 1 if cum_ret > -1 else None
    ann_vol = float(np.std(rets, ddof=1) * np.sqrt(252))
    sharpe = float(np.mean(rets) / np.std(rets, ddof=1) * np.sqrt(252)) if np.std(rets, ddof=1) > 0 else None
    running_max = np.maximum.accumulate(oos_df["oos_nav"].values)
    dd = 1 - oos_df["oos_nav"].values / np.maximum(running_max, 1e-8)
    max_dd = float(np.max(dd))
    return {
        "valid_dates": n,
        "cumulative_return": round(cum_ret, 6),
        "annualized_return": round(ann_ret, 6) if ann_ret else None,
        "annualized_volatility": round(ann_vol, 6),
        "sharpe_ratio": round(sharpe, 4) if sharpe else None,
        "max_drawdown": round(max_dd, 4),
    }
