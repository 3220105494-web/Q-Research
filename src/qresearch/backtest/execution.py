"""Order execution — converts orders to fills or defers."""
import hashlib
import pandas as pd
from qresearch.backtest.models import (
    BacktestConfig, CostConfig, FillRecord, OrderIntent, OrderSide, OrderStatus,
    PositionLot, LotStatus, ShareMode,
)
from qresearch.backtest.costs import compute_buy_costs, compute_sell_costs, buy_fill_price, sell_fill_price
from qresearch.backtest.sizing import compute_shares
from qresearch.backtest.constraints import check_entry_constraint, check_exit_constraint


def execute_orders(
    orders: list[OrderIntent],
    plan_df: pd.DataFrame,
    config: BacktestConfig,
    market_df: pd.DataFrame,
    positions: dict[str, PositionLot],
    cash: float,
    prev_nav: float,
) -> tuple[list[FillRecord], dict[str, PositionLot], float, list[OrderIntent]]:
    """Execute orders for one trading day. Returns (fills, updated_positions, updated_cash, remaining_orders)."""
    fills = []
    grouped = {}
    for o in orders:
        grouped.setdefault(o.scheduled_datetime, []).append(o)

    for dt, day_orders in sorted(grouped.items()):
        sells = [o for o in day_orders if o.side == OrderSide.SELL]
        buys = [o for o in day_orders if o.side == OrderSide.BUY]

        # Process sells first
        for o in sells:
            if o.order_id in positions:
                pos = positions[o.order_id]
                constraint = check_exit_constraint(o.instrument, str(dt)[:10], market_df)
                if not constraint.executable:
                    o.status = OrderStatus.DEFERRED
                    pos.status = LotStatus.EXIT_DEFERRED
                    continue
                row = market_df[(market_df["instrument"] == o.instrument) & (market_df["datetime"] == pd.Timestamp(dt))].iloc[0]
                raw = float(row["open_raw"])
                fp = sell_fill_price(raw, config.cost)
                gross = pos.shares * fp
                costs = compute_sell_costs(gross, config.cost)
                cash += costs["cash_change"]
                fill = FillRecord(
                    fill_id=hashlib.sha256(f"{o.order_id}|SELL|{dt}".encode()).hexdigest()[:16],
                    order_id=o.order_id, cohort_id=o.cohort_id, instrument=o.instrument,
                    side=OrderSide.SELL, datetime=str(dt)[:10],
                    raw_open_price=raw, fill_price=fp, shares=pos.shares,
                    gross_notional=gross, **costs,
                )
                fills.append(fill)
                o.status = OrderStatus.FILLED
                pos.status = LotStatus.CLOSED
                pos.actual_exit_datetime = str(dt)[:10]
                del positions[o.order_id]

        # Process buys
        budget = config.initial_cash * (1 / config.portfolio.holding_period_days) if hasattr(config, 'portfolio') else cash * 0.2
        for o in buys:
            if cash < budget * 0.01:
                o.status = OrderStatus.REJECTED
                continue
            constraint = check_entry_constraint(o.instrument, str(dt)[:10], market_df)
            if not constraint.executable:
                o.status = OrderStatus.CANCELLED
                continue
            row = market_df[(market_df["instrument"] == o.instrument) & (market_df["datetime"] == pd.Timestamp(dt))].iloc[0]
            raw = float(row["open_raw"])
            fp = buy_fill_price(raw, config.cost)
            member_budget = budget / max(len([b for b in buys if b.status == OrderStatus.PLANNED]), 1)
            cost_est = member_budget * (config.cost.buy_commission_bps / 10000 + config.cost.buy_slippage_bps / 10000)
            shares, actual_notional = compute_shares(min(member_budget, cash * 0.99), fp, cost_est, config.share_mode, config.lot_size)
            if shares <= 0:
                o.status = OrderStatus.REJECTED
                continue
            costs = compute_buy_costs(actual_notional, config.cost)
            if cash + costs["cash_change"] < 0:
                o.status = OrderStatus.REJECTED
                continue
            cash += costs["cash_change"]
            fill = FillRecord(
                fill_id=hashlib.sha256(f"{o.order_id}|BUY|{dt}".encode()).hexdigest()[:16],
                order_id=o.order_id, cohort_id=o.cohort_id, instrument=o.instrument,
                side=OrderSide.BUY, datetime=str(dt)[:10],
                raw_open_price=raw, fill_price=fp, shares=shares,
                gross_notional=actual_notional, **costs,
            )
            fills.append(fill)
            o.status = OrderStatus.FILLED
            positions[o.order_id] = PositionLot(
                position_lot_id=o.order_id, cohort_id=o.cohort_id, instrument=o.instrument,
                entry_datetime=str(dt)[:10], planned_exit_datetime=str(dt)[:10],
                shares=shares, entry_raw_price=raw, entry_fill_price=fp,
                entry_notional=actual_notional, entry_cost=costs["total_cost"],
                current_value=actual_notional, status=LotStatus.OPEN,
            )

    return fills, positions, cash, []
