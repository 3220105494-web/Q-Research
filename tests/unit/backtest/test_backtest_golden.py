"""Golden tests for backtest engine."""
import math
import pandas as pd
import pytest

from qresearch.backtest.models import (
    BacktestConfig, CostConfig, OrderIntent, OrderSide, OrderStatus, PositionLot, LotStatus,
    ShareMode, DailyNAV,
)
from qresearch.backtest.costs import compute_buy_costs, compute_sell_costs, buy_fill_price, sell_fill_price
from qresearch.backtest.sizing import compute_shares
from qresearch.backtest.constraints import check_entry_constraint
from qresearch.backtest.execution import execute_orders
from qresearch.backtest.performance import compute_metrics


def _market_df(n_days=30):
    dates = pd.date_range("2023-01-03", periods=n_days, freq="B")
    rows = []
    for d in dates:
        for i in range(5):
            rows.append({"instrument": f"S{i}", "datetime": d, "open_raw": 10.0 + i * 0.1,
                         "open_adj": 10.0 + i * 0.1, "close_raw": 10.1 + i * 0.1})
    return pd.DataFrame(rows)


class TestCosts:
    def test_zero_cost(self):
        cfg = CostConfig()
        c = compute_buy_costs(10000, cfg)
        assert c["total_cost"] == 0
        assert c["cash_change"] == -10000

    def test_commission(self):
        cfg = CostConfig(buy_commission_bps=5)
        c = compute_buy_costs(10000, cfg)
        assert c["commission"] == pytest.approx(5.0)
        assert c["cash_change"] < -10000

    def test_sell_tax(self):
        cfg = CostConfig(sell_tax_bps=10)
        c = compute_sell_costs(10000, cfg)
        assert c["tax"] == pytest.approx(10.0)

    def test_slippage(self):
        cfg = CostConfig(buy_slippage_bps=3, sell_slippage_bps=2)
        fp = buy_fill_price(10.0, cfg)
        assert fp > 10.0
        fp_s = sell_fill_price(10.0, cfg)
        assert fp_s < 10.0

    def test_costs_never_increase_nav(self):
        cfg_zero = CostConfig()
        cfg_cost = CostConfig(buy_commission_bps=5, sell_commission_bps=5, sell_tax_bps=10)
        buy_z = compute_buy_costs(10000, cfg_zero)
        buy_c = compute_buy_costs(10000, cfg_cost)
        assert buy_c["cash_change"] < buy_z["cash_change"]


class TestSizing:
    def test_fractional(self):
        sh, actual = compute_shares(10000, 10.0, 0, ShareMode.FRACTIONAL)
        assert sh == 1000.0
        assert actual == 10000.0

    def test_round_lot(self):
        sh, actual = compute_shares(10000, 10.0, 0, ShareMode.ROUND_LOT, 100)
        assert sh == 1000.0  # 10000/10 = 1000, exact multiple of 100

    def test_round_lot_floor(self):
        sh, actual = compute_shares(10050, 10.0, 0, ShareMode.ROUND_LOT, 100)
        assert sh == 1000.0  # Can't afford 1100 shares


class TestExecution:
    def test_constant_price_no_cost(self):
        mkt = _market_df(30)
        cfg = BacktestConfig(initial_cash=100000, share_mode=ShareMode.FRACTIONAL, lot_size=1)
        orders = [OrderIntent(order_id="o1", plan_id="p1", cohort_id="c1", instrument="S0",
                              side=OrderSide.BUY, scheduled_datetime="2023-01-03")]
        fills, pos, cash, _ = execute_orders(orders, pd.DataFrame(), cfg, mkt, {}, 100000, 100000)
        assert len(fills) == 1
        # Cash should decrease by purchase cost
        assert cash < 100000

    def test_entry_failure_no_position(self):
        mkt = _market_df(5)
        # Make S0 invalid at entry date
        mkt.loc[(mkt["instrument"] == "S0") & (mkt["datetime"] == pd.Timestamp("2023-01-03")), "open_raw"] = None
        orders = [OrderIntent(order_id="o1", plan_id="p1", cohort_id="c1", instrument="S0",
                              side=OrderSide.BUY, scheduled_datetime="2023-01-03")]
        fills, pos, cash, _ = execute_orders(orders, pd.DataFrame(), BacktestConfig(initial_cash=100000), mkt, {}, 100000, 100000)
        assert len(fills) == 0
        assert len(pos) == 0
        assert cash == 100000

    def test_cash_never_negative(self):
        mkt = _market_df(30)
        cfg = BacktestConfig(initial_cash=100, share_mode=ShareMode.FRACTIONAL, lot_size=1)
        orders = [OrderIntent(order_id="o2", plan_id="p2", cohort_id="c2", instrument="S0",
                              side=OrderSide.BUY, scheduled_datetime="2023-01-03")]
        fills, pos, cash, _ = execute_orders(orders, pd.DataFrame(), cfg, mkt, {}, 100, 100)
        if fills:
            assert cash >= 0

    def test_id_stability(self):
        mkt = _market_df(30)
        cfg = BacktestConfig(initial_cash=100000)
        o1 = OrderIntent(order_id="o3", plan_id="p3", cohort_id="c3", instrument="S0",
                         side=OrderSide.BUY, scheduled_datetime="2023-01-03")
        f1, _, _, _ = execute_orders([o1], pd.DataFrame(), cfg, mkt, {}, 100000, 100000)
        f2, _, _, _ = execute_orders([o1], pd.DataFrame(), cfg, mkt, {}, 100000, 100000)
        if f1 and f2:
            assert f1[0].fill_id == f2[0].fill_id

    def test_buy_tiny_cash_fills_fractional(self):
        mkt = _market_df(30)
        cfg = BacktestConfig(initial_cash=0.01, share_mode=ShareMode.FRACTIONAL, lot_size=1)
        o1 = OrderIntent(order_id="o4", plan_id="p4", cohort_id="c4", instrument="S0",
                         side=OrderSide.BUY, scheduled_datetime="2023-01-03")
        fills, _, _, _ = execute_orders([o1], pd.DataFrame(), cfg, mkt, {}, 0.01, 100000)
        assert len(fills) == 1  # Fractional fills tiny amounts

    def test_round_lot_below_minimum(self):
        mkt = _market_df(30)
        cfg = BacktestConfig(initial_cash=1000, share_mode=ShareMode.ROUND_LOT, lot_size=100,
                             cost=CostConfig())
        o1 = OrderIntent(order_id="o5", plan_id="p5", cohort_id="c5", instrument="S0",
                         side=OrderSide.BUY, scheduled_datetime="2023-01-03")
        fills, _, _, _ = execute_orders([o1], pd.DataFrame(), cfg, mkt, {}, 1000, 100000)
        if fills:
            sh = fills[0].shares
            assert sh % 100 == 0 or sh == 0

    def test_round_lot_minimum(self):
        mkt = _market_df(30)
        cfg = BacktestConfig(initial_cash=10000, share_mode=ShareMode.ROUND_LOT, lot_size=100,
                             cost=CostConfig())
        o1 = OrderIntent(order_id="o5", plan_id="p5", cohort_id="c5", instrument="S0",
                         side=OrderSide.BUY, scheduled_datetime="2023-01-03")
        fills, _, cash, _ = execute_orders([o1], pd.DataFrame(), cfg, mkt, {}, 10000, 100000)
        if fills:
            sh = fills[0].shares
            assert sh % 100 == 0 or sh == 0

    def test_sizing_edge_cases(self):
        # Zero notional
        sh, _ = compute_shares(0, 10.0, 0, ShareMode.FRACTIONAL)
        assert sh == 0.0
        # Round lot with tiny budget
        sh, _ = compute_shares(50, 10.0, 0, ShareMode.ROUND_LOT, 100)
        assert sh < 100  # Can't afford even 1 lot


class TestPerformance:
    def test_zero_path(self):
        nav_records = [
            DailyNAV(datetime="2023-01-03", nav=100000.0, net_return=0.0),
            DailyNAV(datetime="2023-01-04", nav=100000.0, net_return=0.0),
            DailyNAV(datetime="2023-01-05", nav=100000.0, net_return=0.0),
        ]
        m = compute_metrics(nav_records)
        assert m["max_drawdown"] == 0.0
        assert m["sharpe_ratio"] is None  # std=0, no excess return

    def test_linear_growth(self):
        nav_records = []
        nav = 100000.0
        for i in range(100):
            ret = 0.001
            nav *= (1 + ret)
            nav_records.append(DailyNAV(datetime=f"2023-01-{3+i:02d}", nav=nav, net_return=ret))
        m = compute_metrics(nav_records)
        assert m["cumulative_return"] > 0
        assert m["annualized_return"] > 0
        assert m["sharpe_ratio"] > 0

    def test_max_drawdown(self):
        navs = [100, 110, 90, 80, 100, 110]
        records = [DailyNAV(datetime="t", nav=n, net_return=0.0) for n in navs]
        m = compute_metrics(records)
        assert m["max_drawdown"] == pytest.approx(0.2727, abs=0.01)  # 80/110 ≈ 0.727, DD=0.273

    def test_nan_if_single_period(self):
        m = compute_metrics([DailyNAV(datetime="t", nav=100.0, net_return=0.0)])
        assert m == {}
