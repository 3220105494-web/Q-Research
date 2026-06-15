"""Backtest domain models."""
from datetime import datetime
from enum import StrEnum
from pydantic import BaseModel, Field


class OrderSide(StrEnum): BUY = "BUY"; SELL = "SELL"
class OrderStatus(StrEnum): PLANNED = "planned"; FILLED = "filled"; REJECTED = "rejected"; DEFERRED = "deferred"; CANCELLED = "cancelled"
class LotStatus(StrEnum): OPEN = "OPEN"; EXIT_DEFERRED = "EXIT_DEFERRED"; CLOSED = "CLOSED"
class ShareMode(StrEnum): FRACTIONAL = "fractional"; ROUND_LOT = "round_lot"
class ValuationMode(StrEnum): ADJUSTED_RETURN_BRIDGE = "adjusted_return_bridge"
class EntryFailurePolicy(StrEnum): CANCEL = "cancel"
class ExitFailurePolicy(StrEnum): DEFER = "defer"
class EndOfDataPolicy(StrEnum): MARK_TO_MARKET = "mark_to_market"


class CostConfig(BaseModel):
    buy_commission_bps: float = 0.0
    sell_commission_bps: float = 0.0
    sell_tax_bps: float = 0.0
    buy_slippage_bps: float = 0.0
    sell_slippage_bps: float = 0.0
    minimum_commission: float = 0.0


class BacktestConfig(BaseModel):
    initial_cash: float = Field(default=1_000_000.0, gt=0)
    execution_price_field: str = "open_raw"
    valuation_mode: ValuationMode = ValuationMode.ADJUSTED_RETURN_BRIDGE
    entry_failure_policy: EntryFailurePolicy = EntryFailurePolicy.CANCEL
    exit_failure_policy: ExitFailurePolicy = ExitFailurePolicy.DEFER
    end_of_data_policy: EndOfDataPolicy = EndOfDataPolicy.MARK_TO_MARKET
    share_mode: ShareMode = ShareMode.FRACTIONAL
    lot_size: int = Field(default=1, ge=1)
    allow_short: bool = False
    allow_leverage: bool = False
    allow_negative_cash: bool = False
    risk_free_rate_annual: float = 0.0
    cost: CostConfig = CostConfig()
    max_exit_delay_sessions: int | None = None


class OrderIntent(BaseModel):
    order_id: str; plan_id: str; cohort_id: str; instrument: str
    side: OrderSide; scheduled_datetime: str
    target_notional: float | None = None
    status: OrderStatus = OrderStatus.PLANNED


class FillRecord(BaseModel):
    fill_id: str; order_id: str; cohort_id: str; instrument: str
    side: OrderSide; datetime: str
    raw_open_price: float; fill_price: float; shares: float
    gross_notional: float; commission: float = 0.0; tax: float = 0.0
    slippage_cost: float = 0.0; total_cost: float = 0.0; cash_change: float = 0.0


class PositionLot(BaseModel):
    position_lot_id: str; cohort_id: str; instrument: str
    entry_datetime: str; planned_exit_datetime: str; actual_exit_datetime: str | None = None
    shares: float; entry_raw_price: float; entry_fill_price: float
    entry_notional: float; entry_cost: float = 0.0; current_value: float = 0.0
    status: LotStatus = LotStatus.OPEN


class DailyNAV(BaseModel):
    datetime: str
    opening_cash: float = 0.0; opening_position_value: float = 0.0
    nav_before_market: float = 0.0; market_pnl: float = 0.0
    commission: float = 0.0; tax: float = 0.0; slippage_cost: float = 0.0
    total_cost: float = 0.0; buy_notional: float = 0.0; sell_notional: float = 0.0
    one_way_turnover: float = 0.0; closing_cash: float = 0.0
    closing_position_value: float = 0.0; gross_exposure: float = 0.0
    net_exposure: float = 0.0; gross_pnl: float = 0.0; net_pnl: float = 0.0
    gross_return: float | None = None; net_return: float | None = None
    nav: float = 0.0; active_cohort_count: int = 0
