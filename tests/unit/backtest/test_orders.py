"""Tests for order generation."""
import pandas as pd
from qresearch.backtest.orders import generate_orders
from qresearch.backtest.models import OrderSide


def _plan_df():
    return pd.DataFrame({
        "plan_id": ["p1"] * 3,
        "cohort_id": ["c1", "c1", "c2"],
        "instrument": ["A", "B", "A"],
        "planned_entry_datetime": ["2023-01-04", "2023-01-04", "2023-01-05"],
        "planned_exit_datetime": ["2023-01-09", "2023-01-09", "2023-01-10"],
        "target_weight": [0.1, 0.1, 0.2],
        "signal_datetime": ["2023-01-03", "2023-01-03", "2023-01-04"],
    })


class TestOrders:
    def test_buy_orders_generated(self):
        orders = generate_orders(_plan_df(), "p1")
        buys = [o for o in orders if o.side == OrderSide.BUY]
        assert len(buys) == 3

    def test_sell_orders_generated(self):
        orders = generate_orders(_plan_df(), "p1")
        sells = [o for o in orders if o.side == OrderSide.SELL]
        assert len(sells) == 3

    def test_order_ids_stable(self):
        o1 = generate_orders(_plan_df(), "p1")
        o2 = generate_orders(_plan_df(), "p1")
        assert [o.order_id for o in o1] == [o.order_id for o in o2]

    def test_different_plans_different_ids(self):
        o1 = generate_orders(_plan_df(), "p1")
        o2 = generate_orders(_plan_df(), "p2")
        assert o1[0].order_id != o2[0].order_id

    def test_buy_sell_ids_different(self):
        orders = generate_orders(_plan_df(), "p1")
        buys = [o for o in orders if o.side == OrderSide.BUY][0]
        sells = [o for o in orders if o.side == OrderSide.SELL][0]
        assert buys.order_id != sells.order_id
