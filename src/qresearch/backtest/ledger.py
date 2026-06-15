"""Daily NAV ledger — records cash, positions, and NAV each trading day."""
from qresearch.backtest.models import DailyNAV


def build_daily_nav(
    dt: str,
    opening_cash: float,
    closing_cash: float,
    position_value_before: float,
    position_value_after: float,
    market_pnl: float,
    fills: list,
    prev_nav: float,
    active_cohorts: int,
) -> DailyNAV:
    """Construct a daily NAV record from cash, positions, and fills."""
    buy_notional = sum(f.gross_notional for f in fills if f.side.value == "BUY")
    sell_notional = sum(f.gross_notional for f in fills if f.side.value == "SELL")
    commission = sum(f.commission for f in fills)
    tax = sum(f.tax for f in fills)
    slippage = sum(f.slippage_cost for f in fills)
    total_cost = commission + tax + slippage
    nav = closing_cash + position_value_after
    gross_pnl = market_pnl
    net_pnl = market_pnl - total_cost
    gross_ret = gross_pnl / prev_nav if prev_nav > 0 else None
    net_ret = net_pnl / prev_nav if prev_nav > 0 else None
    turnover = (buy_notional + sell_notional) / (2 * max(prev_nav, 1)) if prev_nav > 0 else 0.0
    exposure = position_value_after / max(nav, 1) if nav > 0 else 0.0

    return DailyNAV(
        datetime=dt,
        opening_cash=round(opening_cash, 2),
        opening_position_value=round(position_value_before, 2),
        nav_before_market=round(opening_cash + position_value_before, 2),
        market_pnl=round(gross_pnl, 2),
        commission=round(commission, 2),
        tax=round(tax, 2),
        slippage_cost=round(slippage, 2),
        total_cost=round(total_cost, 2),
        buy_notional=round(buy_notional, 2),
        sell_notional=round(sell_notional, 2),
        one_way_turnover=round(turnover, 6),
        closing_cash=round(closing_cash, 2),
        closing_position_value=round(position_value_after, 2),
        gross_exposure=round(exposure, 4),
        net_exposure=round(exposure, 4),
        gross_pnl=round(gross_pnl, 2),
        net_pnl=round(net_pnl, 2),
        gross_return=round(gross_ret, 6) if gross_ret is not None else None,
        net_return=round(net_ret, 6) if net_ret is not None else None,
        nav=round(nav, 2),
        active_cohort_count=active_cohorts,
    )
