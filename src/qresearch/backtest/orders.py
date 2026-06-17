"""Order generation from portfolio plan."""
import hashlib

import pandas as pd

from qresearch.backtest.models import OrderIntent, OrderSide, OrderStatus


def generate_orders(plan_df: pd.DataFrame, plan_id: str) -> list[OrderIntent]:
    """Generate buy/sell orders from target weight plan."""
    orders = []
    for _, row in plan_df.iterrows():
        if row.get("target_weight", 0) <= 0:
            continue
        base = f"{plan_id}|{row['cohort_id']}|{row['instrument']}"
        orders.append(OrderIntent(
            order_id=hashlib.sha256(f"{base}|BUY".encode()).hexdigest()[:16],
            plan_id=plan_id, cohort_id=row["cohort_id"],
            instrument=row["instrument"], side=OrderSide.BUY,
            scheduled_datetime=str(row["planned_entry_datetime"])[:10],
            target_notional=None, status=OrderStatus.PLANNED,
        ))
        orders.append(OrderIntent(
            order_id=hashlib.sha256(f"{base}|SELL".encode()).hexdigest()[:16],
            plan_id=plan_id, cohort_id=row["cohort_id"],
            instrument=row["instrument"], side=OrderSide.SELL,
            scheduled_datetime=str(row["planned_exit_datetime"])[:10],
            target_notional=None, status=OrderStatus.PLANNED,
        ))
    return orders
