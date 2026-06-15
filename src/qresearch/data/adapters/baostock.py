"""BaoStock adapter — real A-share data via injected client for testability."""
import logging

import numpy as np
import pandas as pd

from qresearch.data.adapters.bs_client import (
    BaoStockClient,
    BaoStockConfig,
    RealBaoStockClient,
)
from qresearch.data.catalog import IngestRequest
from qresearch.data.exceptions import IngestError, NetworkError

logger = logging.getLogger(__name__)

_RAW_FIELDS = "date,code,open,high,low,close,preclose,volume,amount,turn,tradestatus,pctChg,isST"
_ADJ_FIELDS = "date,code,open,high,low,close,preclose"


class BaoStockAdapter:
    source_name = "baostock"
    source_version = "0.9.2"

    def __init__(self, config: BaoStockConfig | None = None, client: BaoStockClient | None = None):
        self.config = config or BaoStockConfig()
        self._client = client

    @property
    def client(self) -> BaoStockClient:
        if self._client is None:
            self._client = RealBaoStockClient(self.config)
        return self._client

    def load_raw(self, request: IngestRequest) -> pd.DataFrame:
        instruments = request.instruments or _default_instruments()
        if not instruments:
            raise IngestError("No instruments specified")

        c = self.client
        raw_frames, adj_frames, failed = [], [], []

        try:
            c.login()
        except Exception as e:
            raise NetworkError(f"BaoStock login failed: {e}") from e

        try:
            for code in instruments:
                try:
                    r = c.query(code, _RAW_FIELDS, str(request.start), str(request.end), "d", "3")
                    if r.is_success:
                        raw_frames.append(r.data)
                    else:
                        failed.append({"code": code, "type": "raw", "error": r.error_msg})
                    a = c.query(code, _ADJ_FIELDS, str(request.start), str(request.end), "d", "2")
                    if a.is_success:
                        adj_frames.append(a.data)
                    else:
                        failed.append({"code": code, "type": "adjusted", "error": a.error_msg})
                except Exception as e:
                    failed.append({"code": code, "type": "query", "error": str(e)})
                    if self.config.strict:
                        raise NetworkError(f"Failed to fetch {code}: {e}") from e
        finally:
            c.logout()

        if not raw_frames:
            raise NetworkError("No valid raw data returned")

        raw_df = pd.concat(raw_frames, ignore_index=True)
        adj_df = pd.concat(adj_frames, ignore_index=True) if adj_frames else raw_df.copy()
        merged = _merge_raw_adj(raw_df, adj_df)
        merged["source"] = "baostock"
        merged["source_adjustment"] = "qfq"
        merged["datetime"] = pd.to_datetime(merged["datetime"])
        merged["instrument"] = merged["instrument"].astype(str)
        if failed:
            logger.warning("Partial failure: %d instruments failed", len(failed))
        return merged


def _default_instruments() -> list[str]:
    return [
        "sh.600519", "sh.600036", "sh.601318", "sh.600276", "sh.600900",
        "sh.601166", "sh.601398", "sh.600030", "sh.601288", "sh.600887",
        "sz.000858", "sz.000333", "sz.002415", "sz.000651", "sz.300750",
        "sz.000002", "sz.000725", "sz.002714", "sz.000568", "sz.002304",
    ]


def _merge_raw_adj(raw: pd.DataFrame, adj: pd.DataFrame) -> pd.DataFrame:
    """LEFT join raw and adjusted on code+date. Never overwrites raw with adj."""
    merged = raw.merge(
        adj[["code", "date", "open", "high", "low", "close", "preclose"]],
        on=["code", "date"], how="left", suffixes=("", "_adj"),
    )
    m = merged.rename(columns={
        "code": "instrument", "date": "datetime",
        "open": "open_raw", "high": "high_raw", "low": "low_raw",
        "close": "close_raw", "preclose": "preclose_raw",
        "open_adj": "open_adj", "high_adj": "high_adj",
        "low_adj": "low_adj", "close_adj": "close_adj",
        "tradestatus": "trade_status", "isST": "is_st",
        "pctChg": "pct_change", "turn": "turnover_rate",
    })
    if "preclose_adj" not in m.columns:
        m["preclose_adj"] = m["preclose_raw"]
    for col in m.columns:
        if m[col].dtype == object:
            m.loc[m[col].astype(str).str.strip() == "", col] = np.nan
    m["tradable"] = (
        m.get("trade_status", pd.Series(["1"] * len(m))).astype(str) == "1"
    ) & (pd.to_numeric(m.get("volume", pd.Series([1] * len(m))), errors="coerce") > 0)
    return m
