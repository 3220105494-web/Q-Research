"""Trading calendar — shifts dates by trading sessions, not calendar days."""
from datetime import date

import pandas as pd


class TradingCalendar:
    """Ordered set of trading dates from market data."""

    def __init__(self, dates: list[str] | list[date] | pd.DatetimeIndex):
        sorted_dates = sorted(pd.to_datetime(dates).unique())
        self._dates = sorted_dates
        self._date_set = set(d.date() for d in sorted_dates)

    def shift(self, d: date | str, sessions: int) -> date | None:
        """Shift by N trading sessions forward. Returns None if insufficient."""
        d = pd.Timestamp(d).date()
        idx = None
        for i, td in enumerate(self._dates):
            if td.date() == d:
                idx = i
                break
        if idx is None:
            return None
        target = idx + sessions
        if target < 0 or target >= len(self._dates):
            return None
        return self._dates[target].date()

    def contains(self, d: date) -> bool:
        return d in self._date_set

    def __len__(self) -> int:
        return len(self._dates)
