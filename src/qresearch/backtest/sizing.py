"""Position sizing with lot-size constraints."""
import math

from qresearch.backtest.models import ShareMode


def compute_shares(target_notional: float, fill_price: float, cost_estimate: float, mode: ShareMode, lot_size: int = 100) -> tuple[float, float]:
    """Compute number of shares and actual notional. Returns (shares, actual_notional)."""
    if target_notional <= 0:
        return 0.0, 0.0
    unit_cost = fill_price + (cost_estimate / max(target_notional / max(fill_price, 1e-8), 1e-8))
    raw_shares = target_notional / max(unit_cost, 1e-8)
    if mode == ShareMode.FRACTIONAL:
        return raw_shares, raw_shares * fill_price
    lots = max(1, math.floor(raw_shares / lot_size))
    shares = lots * lot_size
    actual = shares * fill_price
    if actual > target_notional:
        shares = max(0, (lots - 1) * lot_size)
        actual = shares * fill_price
    return float(shares), float(actual)
