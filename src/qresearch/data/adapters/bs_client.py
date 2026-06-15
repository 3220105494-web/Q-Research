"""BaoStock client — protocol + real/fake implementations.

RealBaoStockClient wraps the actual baostock library.
FakeBaoStockClient provides deterministic synthetic data for testing.

Both implement the same protocol so the adapter can be tested
without network access.
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import pandas as pd

from qresearch.data.exceptions import (
    NetworkError,
)

logger = logging.getLogger(__name__)

__all__ = [
    "BaoStockClient",
    "RealBaoStockClient",
    "FakeBaoStockClient",
    "BaoStockQueryResult",
    "BaoStockConfig",
]


@dataclass
class BaoStockConfig:
    max_retries: int = 3
    retry_delay: float = 0.5
    timeout: int = 30
    strict: bool = True  # fail on any instrument failure


@dataclass
class BaoStockQueryResult:
    error_code: str
    error_msg: str = ""
    data: pd.DataFrame | None = None
    fields: list[str] = field(default_factory=list)
    code: str = ""
    adjustflag: str = ""

    @property
    def is_success(self) -> bool:
        return self.error_code == "0" and self.data is not None and len(self.data) > 0


@runtime_checkable
class BaoStockClient(Protocol):
    """Protocol for BaoStock API access."""

    def login(self) -> bool:
        ...

    def logout(self) -> bool:
        ...

    def query(self, code: str, fields: str, start: str, end: str,
              frequency: str, adjustflag: str) -> BaoStockQueryResult:
        ...


class RealBaoStockClient:
    """Production BaoStock client wrapping the real library."""

    def __init__(self, config: BaoStockConfig | None = None):
        self.config = config or BaoStockConfig()
        self._logged_in = False

    def login(self) -> bool:
        import baostock as bs
        lg = bs.login()
        if lg.error_code == "0":
            self._logged_in = True
            return True
        raise NetworkError(f"BaoStock login failed: {lg.error_msg}")

    def logout(self) -> bool:
        if not self._logged_in:
            return True
        try:
            import baostock as bs
            bs.logout()
            return True
        finally:
            self._logged_in = False

    def query(self, code: str, fields: str, start: str, end: str,
              frequency: str, adjustflag: str) -> BaoStockQueryResult:
        import baostock as bs
        for attempt in range(self.config.max_retries):
            try:
                rs = bs.query_history_k_data_plus(
                    code, fields, start_date=start.replace("-", ""),
                    end_date=end.replace("-", ""),
                    frequency=frequency, adjustflag=adjustflag,
                )
                if rs is None:
                    if attempt < self.config.max_retries - 1:
                        time.sleep(self.config.retry_delay)
                        continue
                    return BaoStockQueryResult(error_code="1", error_msg="null response", code=code, adjustflag=adjustflag)

                if rs.error_code != "0":
                    return BaoStockQueryResult(error_code=rs.error_code, error_msg=rs.error_msg, code=code, adjustflag=adjustflag)

                rows = []
                while rs.next():
                    rows.append(rs.get_row_data())
                if not rows:
                    return BaoStockQueryResult(error_code="1", error_msg="empty response", code=code, adjustflag=adjustflag)

                df = pd.DataFrame(rows, columns=rs.fields)
                return BaoStockQueryResult(error_code="0", data=df, fields=rs.fields, code=code, adjustflag=adjustflag)

            except Exception as e:
                if attempt < self.config.max_retries - 1:
                    time.sleep(self.config.retry_delay)
                    continue
                raise NetworkError(f"BaoStock query failed for {code} after {self.config.max_retries} retries: {e}") from e

        raise NetworkError(f"BaoStock query exhausted retries for {code}")


class FakeBaoStockClient:
    """Deterministic fake for testing. Produces clearly distinct raw/adjusted data."""

    def __init__(self, n_days: int = 20, seed: int = 42):
        self.n_days = n_days
        self.rng = __import__("numpy").random.RandomState(seed)
        self.logged_in = False
        self.login_calls = 0
        self.logout_calls = 0
        self.query_calls: list[dict] = []

    def login(self) -> bool:
        self.login_calls += 1
        self.logged_in = True
        return True

    def logout(self) -> bool:
        self.logout_calls += 1
        self.logged_in = False
        return True

    def query(self, code: str, fields: str, start: str, end: str,
              frequency: str, adjustflag: str) -> BaoStockQueryResult:
        self.query_calls.append({"code": code, "fields": fields, "adjustflag": adjustflag})
        dates = pd.bdate_range(start, end)[:self.n_days]
        n = len(dates)

        if adjustflag == "3":
            base = 10.0
        else:
            base = 100.0  # 10x raw for clear distinction

        data = {"date": [d.strftime("%Y-%m-%d") for d in dates]}
        data["code"] = [code] * n
        data["open"] = (base + self.rng.normal(0, base * 0.005, n)).round(2).tolist()
        data["close"] = (base + self.rng.normal(0, base * 0.005, n)).round(2).tolist()
        data["low"] = [min(o, c) - abs(self.rng.normal(0, base * 0.005)) for o, c in zip(data["open"], data["close"])]
        data["high"] = [max(o, c) + abs(self.rng.normal(0, base * 0.005)) for o, c in zip(data["open"], data["close"])]
        data["preclose"] = [data["close"][max(0, i - 1)] for i in range(n)]
        for col in ["open", "high", "low", "close", "preclose"]:
            data[col] = [round(abs(v), 2) for v in data[col]]

        if adjustflag == "3":
            data["volume"] = [float(int(v)) for v in self.rng.lognormal(15, 1, n)]
            data["amount"] = [float(int(v)) for v in self.rng.lognormal(18, 1, n)]
            data["turn"] = self.rng.uniform(0.5, 2, n).round(2).tolist()
            data["tradestatus"] = ["1"] * n
            data["pctChg"] = self.rng.normal(0, 2, n).round(2).tolist()
            data["isST"] = ["0"] * n

        df = pd.DataFrame(data)
        return BaoStockQueryResult(error_code="0", data=df, fields=list(df.columns), code=code, adjustflag=adjustflag)
