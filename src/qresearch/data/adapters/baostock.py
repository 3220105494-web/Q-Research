"""BaoStock adapter — real A-share data.

Network-dependent. All tests decorated with @pytest.mark.network.
"""

import logging
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from qresearch.data.catalog import IngestRequest
from qresearch.data.exceptions import IngestError, NetworkError

logger = logging.getLogger(__name__)


@dataclass
class BaoStockConfig:
    max_retries: int = 3
    retry_delay: float = 0.5
    timeout: int = 30
    instruments_per_call: int = 20


class BaoStockAdapter:
    source_name = "baostock"
    source_version = "0.9.2"

    def __init__(self, config: BaoStockConfig | None = None):
        self.config = config or BaoStockConfig()

    def load_raw(self, request: IngestRequest) -> pd.DataFrame:
        import baostock as bs

        instruments = request.instruments or _default_instruments()
        if not instruments:
            raise IngestError("No instruments specified for baostock ingestion")

        bs.login()
        raw_frames = []
        adj_frames = []

        try:
            for code in instruments:
                for attempt in range(self.config.max_retries):
                    try:
                        # Fetch raw prices (adjustflag=3)
                        raw_df = self._fetch(bs, code, str(request.start), str(request.end), "3")
                        if raw_df is not None:
                            raw_frames.append(raw_df)

                        # Fetch adjusted prices (adjustflag=2)
                        adj_df = self._fetch(bs, code, str(request.start), str(request.end), "2")
                        if adj_df is not None:
                            adj_frames.append(adj_df)
                        break
                    except Exception as e:
                        if attempt == self.config.max_retries - 1:
                            logger.warning("Failed to fetch %s after %d retries: %s",
                                           code, self.config.max_retries, e)
                        else:
                            time.sleep(self.config.retry_delay)
        finally:
            bs.logout()

        if not raw_frames:
            raise NetworkError("BaoStock returned no valid data")

        # Merge raw and adjusted
        raw_combined = pd.concat(raw_frames, ignore_index=True)
        adj_combined = pd.concat(adj_frames, ignore_index=True) if adj_frames else raw_combined.copy()

        # Merge on code + date
        merged = raw_combined.merge(
            adj_combined[["code", "date", "open", "high", "low", "close", "preclose"]],
            on=["code", "date"], how="left", suffixes=("", "_adj_dup"),
        )

        # Rename columns to canonical schema
        merged = merged.rename(columns={
            "code": "instrument",
            "date": "datetime",
            "open": "open_raw",
            "high": "high_raw",
            "low": "low_raw",
            "close": "close_raw",
            "preclose": "preclose_raw",
            "volume": "volume",
            "amount": "amount",
            "turn": "turnover_rate",
            "pctChg": "pct_change",
            "tradestatus": "trade_status",
            "isST": "is_st",
        })

        # Adjusted columns
        if "open_adj_dup" not in merged.columns:
            merged["open_adj"] = merged["open_raw"]
            merged["high_adj"] = merged["high_raw"]
            merged["low_adj"] = merged["low_raw"]
            merged["close_adj"] = merged["close_raw"]
        else:
            merged = merged.rename(columns={
                "open_adj_dup": "open_adj",
                "high_adj_dup": "high_adj",
                "low_adj_dup": "low_adj",
                "close_adj_dup": "close_adj",
            })

        # Add preclose to adj if missing
        if "preclose_adj" not in merged.columns:
            merged["preclose_adj"] = merged["preclose_raw"]

        # Convert empty strings to NaN
        for col in merged.columns:
            if merged[col].dtype == object:
                merged.loc[merged[col].astype(str).str.strip() == "", col] = np.nan

        # Tradability
        status_ok = merged["trade_status"].astype(str) == "1"
        volume_ok = pd.to_numeric(merged["volume"], errors="coerce") > 0
        merged["tradable"] = status_ok & volume_ok

        # Metadata
        merged["source"] = "baostock"
        merged["source_adjustment"] = "qfq"
        merged["datetime"] = pd.to_datetime(merged["datetime"])
        merged["instrument"] = merged["instrument"].astype(str)

        return merged

    def _fetch(self, bs, code: str, start: str, end: str, adjustflag: str) -> pd.DataFrame | None:
        rs = bs.query_history_k_data_plus(
            code, "date,code,open,high,low,close,preclose,volume,amount,turn,tradestatus,pctChg,isST",
            start_date=start.replace("-", ""), end_date=end.replace("-", ""),
            frequency="d", adjustflag=adjustflag,
        )
        if rs is None or rs.error_code != "0":
            return None
        rows = []
        while rs.next():
            rows.append(rs.get_row_data())
        if not rows:
            return None
        return pd.DataFrame(rows, columns=rs.fields)


def _default_instruments() -> list[str]:
    """Default CSI 300 constituent codes for demo."""
    return [
        "sh.600519", "sh.600036", "sh.601318", "sh.600276", "sh.600900",
        "sh.601166", "sh.601398", "sh.600030", "sh.601288", "sh.600887",
        "sz.000858", "sz.000333", "sz.002415", "sz.000651", "sz.300750",
        "sz.000002", "sz.000725", "sz.002714", "sz.000568", "sz.002304",
    ]
