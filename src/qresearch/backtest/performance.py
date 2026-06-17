"""Performance metrics from NAV history."""
import math

import numpy as np

from qresearch.backtest.models import DailyNAV


def compute_metrics(nav_records: list[DailyNAV], risk_free_rate: float = 0.0) -> dict:
    """Compute standard performance metrics from daily NAV."""
    if len(nav_records) < 2:
        return {}
    navs = [r.nav for r in nav_records]
    net_rets = [r.net_return for r in nav_records if r.net_return is not None]

    initial = navs[0]
    final = navs[-1]
    cumulative = (final / initial - 1) if initial > 0 else None
    n = len(net_rets)
    if n < 2:
        return {"initial_nav": initial, "final_nav": final, "cumulative_return": cumulative}

    mean_ret = np.mean(net_rets)
    std_ret = np.std(net_rets, ddof=1)
    ann_ret = (final / initial) ** (252 / n) - 1 if initial > 0 else None
    ann_vol = std_ret * math.sqrt(252) if std_ret > 0 else None
    rf_daily = (1 + risk_free_rate) ** (1 / 252) - 1
    sharpe = (mean_ret - rf_daily) / std_ret * math.sqrt(252) if std_ret > 0 else None
    sortino_down = np.std([r for r in net_rets if r < 0], ddof=1) if any(r < 0 for r in net_rets) else None
    sortino = (mean_ret - rf_daily) / sortino_down * math.sqrt(252) if sortino_down and sortino_down > 0 else None

    running_max = np.maximum.accumulate(navs)
    dd = 1 - np.array(navs) / np.maximum(running_max, 1e-8)
    max_dd = float(np.max(dd))
    max_dd_idx = int(np.argmax(dd))
    calmar = ann_ret / max_dd if max_dd > 0 and ann_ret else None

    pos_days = sum(1 for r in net_rets if r > 0)

    total_cost = sum(r.total_cost for r in nav_records)
    total_buy = sum(r.buy_notional for r in nav_records)
    total_sell = sum(r.sell_notional for r in nav_records)
    avg_turn = np.mean([r.one_way_turnover for r in nav_records]) if nav_records else 0.0

    return {
        "start_date": nav_records[0].datetime, "end_date": nav_records[-1].datetime,
        "trading_days": n, "initial_nav": round(initial, 2), "final_nav": round(final, 2),
        "cumulative_return": round(cumulative, 6) if cumulative else None,
        "annualized_return": round(ann_ret, 6) if ann_ret else None,
        "annualized_volatility": round(ann_vol, 6) if ann_vol else None,
        "sharpe_ratio": round(sharpe, 4) if sharpe else None,
        "sortino_ratio": round(sortino, 4) if sortino else None,
        "max_drawdown": round(max_dd, 4),
        "calmar_ratio": round(calmar, 4) if calmar else None,
        "positive_day_ratio": round(pos_days / n, 4) if n > 0 else None,
        "average_one_way_turnover": round(avg_turn, 6),
        "total_commission": round(sum(r.commission for r in nav_records), 2),
        "total_tax": round(sum(r.tax for r in nav_records), 2),
        "total_cost": round(total_cost, 2),
    }
