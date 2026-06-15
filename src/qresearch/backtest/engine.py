"""Backtest engine — runs daily event loop over all trading dates."""
import pandas as pd

from qresearch.backtest.models import BacktestConfig, DailyNAV, OrderStatus, OrderSide
from qresearch.backtest.orders import generate_orders
from qresearch.backtest.execution import execute_orders
from qresearch.backtest.valuation import value_position
from qresearch.backtest.ledger import build_daily_nav
from qresearch.backtest.performance import compute_metrics


def run_backtest(
    plan_df: pd.DataFrame,
    config: BacktestConfig,
    market_df: pd.DataFrame,
) -> tuple[list[DailyNAV], dict, list, dict]:
    """Run full deterministic backtest. Returns (nav_records, positions, fills, metrics)."""
    orders = generate_orders(plan_df, plan_df.iloc[0].get("plan_id", "p1") if len(plan_df) > 0 else "p1")
    all_fills = []
    positions = {}
    cash = config.initial_cash
    nav_records = []
    prev_adj = {}

    dates = sorted(market_df["datetime"].unique())
    for i, dt in enumerate(dates):
        dt_str = str(dt)[:10]
        day_market = market_df[market_df["datetime"] == dt]

        # Get current adjusted prices for valuation
        curr_adj = {}
        for _, row in day_market.iterrows():
            inst = row["instrument"]
            if "open_adj" in row.index:
                curr_adj[inst] = float(row["open_adj"]) if pd.notna(row.get("open_adj")) else None

        # Value existing positions
        pos_value_before = sum(p.current_value for p in positions.values() if p.status.value != "CLOSED")
        if i > 0 and prev_adj and curr_adj:
            value_position(positions, prev_adj, curr_adj)
        pos_value_after_market = sum(p.current_value for p in positions.values() if p.status.value != "CLOSED")
        market_pnl = pos_value_after_market - pos_value_before

        # Execute orders for this date
        day_orders = [o for o in orders if str(o.scheduled_datetime)[:10] == dt_str]
        if day_orders:
            fills, positions, cash, _ = execute_orders(
                day_orders, plan_df, config, day_market, positions, cash,
                nav_records[-1].nav if nav_records else config.initial_cash,
            )
            all_fills.extend(fills)

        # After-market valuation
        pos_value_after = sum(p.current_value for p in positions.values() if p.status.value != "CLOSED")
        active_cohorts = len(set(p.cohort_id for p in positions.values() if p.status.value == "OPEN"))
        prev_nav = nav_records[-1].nav if nav_records else config.initial_cash

        ledger = build_daily_nav(
            dt_str, opening_cash=cash, closing_cash=cash,
            position_value_before=pos_value_before,
            position_value_after=pos_value_after,
            market_pnl=market_pnl, fills=all_fills[-len(day_orders):] if day_orders else [],
            prev_nav=prev_nav, active_cohorts=active_cohorts,
        )
        nav_records.append(ledger)
        prev_adj = curr_adj

    metrics = compute_metrics(nav_records, config.risk_free_rate_annual)
    return nav_records, positions, all_fills, metrics
