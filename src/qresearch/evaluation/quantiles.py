"""Quantile return analysis (research diagnostic, not tradable PnL)."""
import numpy as np
import pandas as pd


def compute_quantile_returns(aligned: pd.DataFrame, n_quantiles: int = 5, min_assets: int = 20) -> pd.DataFrame:
    """Group stocks into quantiles by factor value each day, compute mean forward return."""
    valid = aligned[aligned["evaluation_valid"]].copy()
    if len(valid) == 0:
        return pd.DataFrame()

    results = []
    for dt, grp in valid.groupby("datetime"):
        n = len(grp)
        if n < min_assets:
            continue
        fv = grp["factor_value"].values.astype(float)
        fr = grp["forward_return"].values.astype(float)
        mask = ~(np.isnan(fv) | np.isnan(fr))
        fv = fv[mask]; fr = fr[mask]
        if len(fv) < min_assets:
            continue
        unique_count = len(np.unique(fv))
        actual_q = min(n_quantiles, unique_count)
        ranks = np.argsort(np.argsort(fv)).astype(float)
        pct = ranks / max(len(fv) - 1, 1)
        labels = np.floor(pct * actual_q).astype(int)
        labels = np.clip(labels, 0, actual_q - 1)

        for q in range(actual_q):
            q_mask = labels == q
            if q_mask.sum() > 0:
                results.append({
                    "datetime": dt, "quantile": q + 1,
                    "asset_count": int(q_mask.sum()),
                    "mean_forward_return": float(np.mean(fr[q_mask])),
                    "actual_quantiles": actual_q,
                    "requested_quantiles": n_quantiles,
                })

    df = pd.DataFrame(results)
    if len(df) == 0:
        return pd.DataFrame()
    return df.sort_values(["datetime", "quantile"]).reset_index(drop=True)


def compute_quantile_summary(qdf: pd.DataFrame) -> dict:
    """Aggregate quantile returns across dates."""
    if len(qdf) == 0:
        return {}
    summary = []
    for q, grp in qdf.groupby("quantile"):
        summary.append({
            "quantile": q,
            "valid_date_count": len(grp),
            "mean_daily_return": round(float(grp["mean_forward_return"].mean()), 6),
        })
    # High-minus-low
    if len(summary) >= 2:
        hml = summary[-1]["mean_daily_return"] - summary[0]["mean_daily_return"]
    else:
        hml = None
    return {"quantiles": summary, "high_minus_low": hml}
