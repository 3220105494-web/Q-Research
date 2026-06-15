"""Transaction cost computation."""
from qresearch.backtest.models import CostConfig


def compute_buy_costs(gross_notional: float, cfg: CostConfig) -> dict:
    comm = max(gross_notional * cfg.buy_commission_bps / 10000, cfg.minimum_commission)
    slip = gross_notional * cfg.buy_slippage_bps / 10000
    total = comm + slip
    return {"commission": comm, "tax": 0.0, "slippage_cost": slip, "total_cost": total, "cash_change": -(gross_notional + total)}


def compute_sell_costs(gross_notional: float, cfg: CostConfig) -> dict:
    comm = max(gross_notional * cfg.sell_commission_bps / 10000, cfg.minimum_commission)
    tax = gross_notional * cfg.sell_tax_bps / 10000
    slip = gross_notional * cfg.sell_slippage_bps / 10000
    total = comm + tax + slip
    return {"commission": comm, "tax": tax, "slippage_cost": slip, "total_cost": total, "cash_change": gross_notional - total}


def buy_fill_price(raw_open: float, cfg: CostConfig) -> float:
    return raw_open * (1 + cfg.buy_slippage_bps / 10000)


def sell_fill_price(raw_open: float, cfg: CostConfig) -> float:
    return raw_open * (1 - cfg.sell_slippage_bps / 10000)
