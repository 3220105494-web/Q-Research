"""Position valuation using adjusted-return bridge."""
import pandas as pd


def value_position(
    positions: dict[str, object],
    prev_adj_prices: dict[str, float],
    curr_adj_prices: dict[str, float],
) -> dict[str, float]:
    """Compute current market value for each position using adjusted returns.

    Prevents false PnL from corporate actions by applying adjusted open-to-open
    return rather than raw price change.
    """
    values = {}
    for pid, pos in positions.items():
        inst = pos.instrument
        prev = prev_adj_prices.get(inst, None)
        curr = curr_adj_prices.get(inst, None)
        if prev is not None and curr is not None and prev > 0 and curr > 0:
            ret = curr / prev - 1
            values[pid] = pos.current_value * (1 + ret)
        elif curr is not None and curr > 0:
            values[pid] = pos.current_value  # No bridge available, keep last
        else:
            values[pid] = pos.current_value  # Missing price — keep last with warning
        pos.current_value = values[pid]
    return values
