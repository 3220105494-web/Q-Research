"""Deterministic factor evaluator — computes factor values from canonical AST.

Operates on normalized MarketData. Cross-sectional ops grouped by datetime.
Time-series ops grouped by instrument. Never uses future data.
"""

import numpy as np
import pandas as pd

from qresearch.data.query import MarketDataQueryService
from qresearch.data.schemas import PRIMARY_KEY
from qresearch.factors.dsl.ast import (
    BinaryOpNode,
    CrossSectionalOpNode,
    FieldNode,
    Node,
    NumberNode,
    TimeSeriesOpNode,
    UnaryOpNode,
)

_FIELD_MAP = {
    "OPEN_ADJ": "open_adj", "HIGH_ADJ": "high_adj", "LOW_ADJ": "low_adj", "CLOSE_ADJ": "close_adj",
    "OPEN_RAW": "open_raw", "HIGH_RAW": "high_raw", "LOW_RAW": "low_raw", "CLOSE_RAW": "close_raw",
    "PRECLOSE_RAW": "preclose_raw", "VOLUME": "volume", "AMOUNT": "amount", "TURNOVER_RATE": "turnover_rate",
}


class FactorEvaluator:
    """Evaluate canonical factor AST on normalized market data."""

    def __init__(self, query_service: MarketDataQueryService | None = None):
        self._query = query_service or MarketDataQueryService()
        self._cache: dict[str, np.ndarray] = {}

    def evaluate(
        self, node: Node, dataset_id: str,
        start: str | None = None, end: str | None = None,
        instruments: list[str] | None = None,
    ) -> pd.DataFrame:
        """Compute factor values. Returns DataFrame with instrument, datetime, factor_value."""
        df = self._query.load(dataset_id, instruments=instruments, start=start, end=end,
                              columns=["instrument", "datetime"] + list(_FIELD_MAP.values()))
        df = df.sort_values(PRIMARY_KEY).reset_index(drop=True)
        keys = df[["instrument", "datetime"]].copy()
        self._cache.clear()
        values = self._eval(node, df)
        result = keys.copy()
        result["factor_value"] = values
        return result

    def _eval(self, node: Node, df: pd.DataFrame) -> np.ndarray:
        if isinstance(node, FieldNode):
            col = _FIELD_MAP.get(node.name)
            if col and col in df.columns:
                return df[col].values.astype(float)
            raise KeyError(f"Field not in data: {node.name}")

        if isinstance(node, NumberNode):
            return np.full(len(df), float(node.value))

        if isinstance(node, UnaryOpNode):
            a = self._eval(node.operand, df)
            return _apply_unary(node.op, a)

        if isinstance(node, BinaryOpNode):
            a = self._eval(node.left, df)
            b = self._eval(node.right, df)
            return _apply_binary(node.op, a, b)

        if isinstance(node, TimeSeriesOpNode):
            a = self._eval(node.operand, df)
            b = self._eval(node.operand2, df) if node.operand2 else None
            w = int(node.window) if node.window else 1
            return _apply_ts(node.op, a, b, w, df["instrument"].values)

        if isinstance(node, CrossSectionalOpNode):
            a = self._eval(node.operand, df)
            lo = float(node.lower) if node.lower is not None else None
            hi = float(node.upper) if node.upper is not None else None
            return _apply_cs(node.op, a, lo, hi, df["datetime"].values)

        raise ValueError(f"Unknown node: {type(node)}")


def _apply_unary(op: str, a: np.ndarray) -> np.ndarray:
    if op == "NEG": return -a
    if op == "ABS": return np.abs(a)
    if op == "LOG": return np.where(a > 0, np.log(a), np.nan)
    if op == "SIGN": return np.sign(a)
    raise ValueError(f"Unknown unary: {op}")


def _apply_binary(op: str, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if op == "ADD": return a + b
    if op == "SUB": return a - b
    if op == "MUL": return a * b
    if op == "DIV": return np.where(b != 0, a / b, np.nan)
    if op == "MIN": return np.minimum(a, b)
    if op == "MAX": return np.maximum(a, b)
    raise ValueError(f"Unknown binary: {op}")


def _apply_ts(op: str, a: np.ndarray, b: np.ndarray | None, w: int, groups: np.ndarray) -> np.ndarray:
    result = np.full(len(a), np.nan)
    for inst in np.unique(groups):
        mask = groups == inst
        result[mask] = _ts_op(op, a[mask], 0 if b is None else b[mask], w)
    return result


def _ts_op(op: str, a: np.ndarray, b: np.ndarray | int, w: int) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    n = len(a)
    out = np.full(n, np.nan)

    def _roll(fn):
        for t in range(w - 1, n):
            out[t] = fn(a[t - w + 1:t + 1])

    if op == "REF": out[w:] = a[:n - w]; return out
    if op == "DELTA": out[w:] = a[w:] - a[:n - w]; return out
    if op == "RETURN": out[w:] = a[w:] / np.maximum(np.abs(a[:n - w]), 1e-8) - 1; return out
    if op == "TS_MEAN":
        for t in range(w - 1, n): out[t] = np.nanmean(a[t - w + 1:t + 1])
        return out
    if op == "TS_STD":
        for t in range(w - 1, n): out[t] = np.nanstd(a[t - w + 1:t + 1], ddof=0)
        return out
    if op == "TS_MIN":
        for t in range(w - 1, n): out[t] = np.nanmin(a[t - w + 1:t + 1])
        return out
    if op == "TS_MAX":
        for t in range(w - 1, n): out[t] = np.nanmax(a[t - w + 1:t + 1])
        return out
    if op == "TS_SUM":
        for t in range(w - 1, n): out[t] = np.nansum(a[t - w + 1:t + 1])
        return out
    if op == "EMA":
        alpha = 2.0 / (w + 1)
        out[0] = a[0]
        for t in range(1, n): out[t] = alpha * a[t] + (1 - alpha) * out[t - 1]
        return out
    if op == "TS_RANK":
        for t in range(w - 1, n): out[t] = np.argsort(np.argsort(a[t - w + 1:t + 1]))[-1] / max(w - 1, 1)
        return out
    if op == "TS_CORR":
        b_arr = np.asarray(b, dtype=float) if isinstance(b, np.ndarray) else np.full(n, float(b))
        for t in range(w - 1, n):
            aw = a[t - w + 1:t + 1]; bw = b_arr[t - w + 1:t + 1]
            mask = ~(np.isnan(aw) | np.isnan(bw))
            if mask.sum() < 3: continue
            c = np.corrcoef(aw[mask], bw[mask])[0, 1]
            out[t] = c if not np.isnan(c) else np.nan
        return out
    if op == "TS_COV":
        b_arr = np.asarray(b, dtype=float) if isinstance(b, np.ndarray) else np.full(n, float(b))
        for t in range(w - 1, n):
            aw = a[t - w + 1:t + 1]; bw = b_arr[t - w + 1:t + 1]
            mask = ~(np.isnan(aw) | np.isnan(bw))
            if mask.sum() < 3: continue
            out[t] = np.cov(aw[mask], bw[mask])[0, 1]
        return out
    raise ValueError(f"Unknown TS op: {op}")


def _apply_cs(op: str, a: np.ndarray, lo: float | None, hi: float | None, dates: np.ndarray) -> np.ndarray:
    result = np.full(len(a), np.nan)
    for dt in np.unique(dates):
        mask = dates == dt
        vals = a[mask].astype(float)
        if op == "CS_RANK":
            ranked = np.argsort(np.argsort(vals)).astype(float)
            result[mask] = ranked / max(len(vals) - 1, 1)
        elif op == "CS_ZSCORE":
            mu = np.nanmean(vals); sg = np.nanstd(vals)
            result[mask] = (vals - mu) / max(sg, 1e-8) if sg > 0 else np.nan
        elif op == "WINSORIZE":
            lo_v = np.nanpercentile(vals, lo * 100) if lo else None
            hi_v = np.nanpercentile(vals, hi * 100) if hi else None
            result[mask] = np.clip(vals, lo_v, hi_v) if lo_v is not None and hi_v is not None else vals
    return result
