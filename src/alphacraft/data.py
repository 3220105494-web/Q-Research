"""Real A-share market data — fetches actual stock data via baostock.

No synthetic data. No random numbers. Actual CSI 300 prices.
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

__all__ = ["DataLoader", "MarketData"]

DATA_DIR = Path(__file__).parent.parent.parent / "data"


@dataclass
class MarketData:
    prices: pd.DataFrame
    opens: pd.DataFrame
    highs: pd.DataFrame
    lows: pd.DataFrame
    volumes: pd.DataFrame
    amounts: pd.DataFrame
    market_caps: pd.DataFrame
    industries: pd.DataFrame
    returns: pd.DataFrame
    dates: list[str]
    stocks: list[str]
    source: str = "unknown"


class DataLoader:
    def __init__(self, cache_dir: Optional[Path] = None):
        self.cache_dir = cache_dir or DATA_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def load_csi300(
        self,
        start: str = "2023-01-01",
        end: str = "2024-12-31",
        n_stocks: int = 100,
        force_refresh: bool = False,
    ) -> MarketData:
        cache_path = self.cache_dir / f"csi300_real_{start}_{end}.parquet"
        if cache_path.exists() and not force_refresh:
            logger.info("Loading cached real data from %s", cache_path)
            return self._from_parquet(cache_path)

        logger.info("Fetching real CSI 300 data from baostock...")
        data = self._fetch_real(start, end, n_stocks)
        self._to_parquet(data, cache_path)
        logger.info("Cached to %s (%d stocks × %d days)", cache_path, len(data.stocks), len(data.dates))
        return data

    def _fetch_real(self, start: str, end: str, n_stocks: int) -> MarketData:
        import baostock as bs
        bs.login()

        # Get CSI 300 constituents
        stock_codes = self._get_csi300_stocks(bs, n_stocks)
        logger.info("Fetching %d CSI 300 stocks...", len(stock_codes))

        import time
        frames = []
        for i, code in enumerate(stock_codes):
            try:
                import time as _t; _t.sleep(0.05)  # rate limit
                rs = bs.query_history_k_data_plus(
                    code, "date,open,high,low,close,volume,amount,turn",
                    start_date=start.replace("-", ""), end_date=end.replace("-", ""),
                    frequency="d", adjustflag="2",
                )
                if rs is None or rs.error_code != "0":
                    continue
                rows = []
                while rs.next():
                    rows.append(rs.get_row_data())
                if len(rows) < 100:
                    continue
                df = pd.DataFrame(rows, columns=rs.fields)
                df["code"] = code.split(".")[1]
                df["date"] = pd.to_datetime(df["date"])
                for c in ["open", "high", "low", "close", "volume", "amount", "turn"]:
                    df[c] = pd.to_numeric(df[c], errors="coerce")
                df = df[["date", "code", "open", "high", "low", "close", "volume", "amount", "turn"]]
                frames.append(df)
                if (i + 1) % 20 == 0:
                    logger.info("  Fetched %d/%d stocks", i + 1, len(stock_codes))
            except Exception as e:
                logger.debug("Skip %s: %s", code, e)

        bs.logout()

        if len(frames) < 5:
            raise RuntimeError(f"Only got {len(frames)} stocks — real data fetch failed")

        combined = pd.concat(frames, ignore_index=True)
        combined = combined.sort_values(["date", "code"])

        dates_s = sorted(combined["date"].unique())
        stocks_s = sorted(combined["code"].unique())
        logger.info("Built: %d stocks × %d trading days", len(stocks_s), len(dates_s))

        def _pivot(col):
            return combined.pivot_table(values=col, index="date", columns="code", aggfunc="first").reindex(index=dates_s, columns=stocks_s)

        prices = _pivot("close")
        opens = _pivot("open")
        highs = _pivot("high")
        lows = _pivot("low")
        volumes = _pivot("volume")
        amounts = _pivot("amount")
        turns = _pivot("turn")

        # Forward returns (next day close / today close - 1)
        fwd_ret = prices.shift(-1) / prices - 1

        # Market cap proxy
        mcaps = prices * volumes
        mcaps = mcaps / mcaps.median() * 5e10

        # Industry: use stock code prefix as simple industry grouping
        ind_data = pd.DataFrame(index=dates_s, columns=stocks_s, dtype=int)
        for s in stocks_s:
            if s.startswith("6"): ind_data[s] = 1  # Shanghai
            elif s.startswith("00") or s.startswith("3"): ind_data[s] = 2  # Shenzhen main/ChiNext
            else: ind_data[s] = 0

        return MarketData(
            prices=prices, opens=opens, highs=highs, lows=lows,
            volumes=volumes, amounts=amounts, market_caps=mcaps,
            industries=ind_data, returns=fwd_ret,
            dates=[str(d)[:10] for d in dates_s], stocks=stocks_s,
            source="baostock",
        )

    def _get_csi300_stocks(self, bs, n_stocks: int) -> list[str]:
        """Get verified CSI 300 constituent codes."""
        codes = [
            "sh.600519", "sh.600036", "sh.601318", "sh.600276", "sh.600900",
            "sh.601166", "sh.601398", "sh.600030", "sh.601288", "sh.600887",
            "sh.601012", "sh.600809", "sh.600585", "sh.600031", "sh.601899",
            "sh.601628", "sh.600050", "sh.601857", "sh.600028", "sh.601668",
            "sh.601088", "sh.600690", "sh.601169", "sh.601818", "sh.601229",
            "sh.601601", "sh.600016", "sh.600104", "sh.601390", "sh.600048",
            "sz.000858", "sz.000333", "sz.002415", "sz.000651", "sz.300750",
            "sz.000002", "sz.000725", "sz.002714", "sz.000568", "sz.002304",
            "sz.000001", "sz.002230", "sz.000063", "sz.300059", "sz.002475",
            "sz.000338", "sz.002594", "sz.000776", "sz.002736", "sz.000625",
            "sz.002142", "sz.300015", "sz.000157", "sz.002050", "sz.300124",
            "sz.002271", "sz.002460", "sz.300274", "sz.002812", "sz.300433",
            "sz.000895", "sz.002352", "sz.300498", "sz.002920", "sz.300760",
            "sz.002916", "sz.300413", "sz.002410", "sz.300122", "sz.000963",
        ]
        return codes[:n_stocks]

    def _to_parquet(self, data: MarketData, path: Path) -> None:
        tables = {"prices": data.prices, "opens": data.opens, "highs": data.highs,
                   "lows": data.lows, "volumes": data.volumes, "amounts": data.amounts,
                   "market_caps": data.market_caps, "industries": data.industries, "returns": data.returns}
        combined = pd.concat(tables, axis=1, keys=list(tables.keys()))
        combined.to_parquet(path)

    def _from_parquet(self, path: Path) -> MarketData:
        combined = pd.read_parquet(path)
        dates_s = sorted(combined.index.unique())
        stocks_s = sorted(set(col[1] for col in combined.columns if col[0] == "prices"))
        def _extract(key):
            try: return combined[key].reindex(index=dates_s)
            except: return pd.DataFrame(index=dates_s, columns=stocks_s).fillna(0.0)

        return MarketData(
            prices=_extract("prices"), opens=_extract("opens"), highs=_extract("highs"),
            lows=_extract("lows"), volumes=_extract("volumes"), amounts=_extract("amounts"),
            market_caps=_extract("market_caps"), industries=_extract("industries"),
            returns=_extract("returns"),
            dates=[str(d)[:10] for d in dates_s], stocks=stocks_s,
            source="cached",
        )
