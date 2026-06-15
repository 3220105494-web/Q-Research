"""Token definitions for factor DSL."""

# Canonical field names (UPPER_CASE)
CANONICAL_FIELDS = {
    "OPEN_ADJ", "HIGH_ADJ", "LOW_ADJ", "CLOSE_ADJ",
    "OPEN_RAW", "HIGH_RAW", "LOW_RAW", "CLOSE_RAW", "PRECLOSE_RAW",
    "VOLUME", "AMOUNT", "TURNOVER_RATE",
}

# Forbidden fields (label/future)
FORBIDDEN_FIELDS = {
    "FORWARD_RETURN", "LABEL", "TARGET", "NEXT_OPEN", "NEXT_CLOSE", "FUTURE_RETURN",
}

# Legacy → Canonical mappings
LEGACY_ALIASES = {
    "open": "OPEN_RAW", "high": "HIGH_RAW", "low": "LOW_RAW", "close": "CLOSE_RAW",
    "volume": "VOLUME", "amount": "AMOUNT",
    "rank": "CS_RANK", "zscore": "CS_ZSCORE",
    "add": "ADD", "sub": "SUB", "mul": "MUL", "div": "DIV",
    "neg": "NEG", "abs": "ABS", "log": "LOG", "sign": "SIGN",
    "min": "MIN", "max": "MAX",
    "ts_delta": "DELTA", "ts_mean": "TS_MEAN", "ts_std": "TS_STD",
    "ts_sum": "TS_SUM", "ts_min": "TS_MIN", "ts_max": "TS_MAX",
    "ts_rank": "TS_RANK", "ts_corr": "TS_CORR", "ts_cov": "TS_COV",
    "ts_delay": "REF", "ts_ema": "EMA",
    "winsorize": "WINSORIZE",
}
