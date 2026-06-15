"""Factor expression function library and variable registry."""

from dataclasses import dataclass


@dataclass(frozen=True)
class FunctionDef:
    name: str
    arg_types: list[str]     # "expression" | "number" | "grouping"
    description: str
    category: str             # unary | binary | time_series | cross_sectional


BUILTIN_FUNCTIONS: dict[str, FunctionDef] = {
    # ---- Unary operators ----
    "abs":   FunctionDef("abs",   ["expression"], "Absolute value", "unary"),
    "log":   FunctionDef("log",   ["expression"], "log(x); x must be > 0", "unary"),
    "sign":  FunctionDef("sign",  ["expression"], "Sign: +1, 0, -1", "unary"),
    "rsqrt": FunctionDef("rsqrt", ["expression"], "1/sqrt(x); x must be > 0", "unary"),
    "neg":   FunctionDef("neg",   ["expression"], "Negation: -x", "unary"),

    # ---- Binary operators ----
    "add": FunctionDef("add", ["expression", "expression"], "Element-wise addition", "binary"),
    "sub": FunctionDef("sub", ["expression", "expression"], "Element-wise subtraction", "binary"),
    "mul": FunctionDef("mul", ["expression", "expression"], "Element-wise multiplication", "binary"),
    "div": FunctionDef("div", ["expression", "expression"], "Element-wise division", "binary"),
    "pow": FunctionDef("pow", ["expression", "number"], "Raise to power", "binary"),
    "max": FunctionDef("max", ["expression", "expression"], "Element-wise maximum", "binary"),
    "min": FunctionDef("min", ["expression", "expression"], "Element-wise minimum", "binary"),

    # ---- Time-series operators (rolling window, daily bars) ----
    "ts_mean":   FunctionDef("ts_mean",   ["expression", "number"], "Rolling mean over d days", "time_series"),
    "ts_std":    FunctionDef("ts_std",    ["expression", "number"], "Rolling std dev over d days", "time_series"),
    "ts_sum":    FunctionDef("ts_sum",    ["expression", "number"], "Rolling sum over d days", "time_series"),
    "ts_min":    FunctionDef("ts_min",    ["expression", "number"], "Rolling min over d days", "time_series"),
    "ts_max":    FunctionDef("ts_max",    ["expression", "number"], "Rolling max over d days", "time_series"),
    "ts_delta":  FunctionDef("ts_delta",  ["expression", "number"], "Change: x_t - x_{t-d}", "time_series"),
    "ts_pct":    FunctionDef("ts_pct",    ["expression", "number"], "Pct change: (x_t - x_{t-d}) / x_{t-d}", "time_series"),
    "ts_median": FunctionDef("ts_median", ["expression", "number"], "Rolling median over d days", "time_series"),
    "ts_skew":   FunctionDef("ts_skew",   ["expression", "number"], "Rolling skewness over d days", "time_series"),
    "ts_kurt":   FunctionDef("ts_kurt",   ["expression", "number"], "Rolling kurtosis over d days", "time_series"),
    "ts_rank":   FunctionDef("ts_rank",   ["expression", "number"],
                             "Percentile rank of x_t within its own d-day history", "time_series"),
    "ts_zscore": FunctionDef("ts_zscore", ["expression", "number"],
                             "Rolling z-score: (x - mean) / std over d days", "time_series"),
    "ts_delay":  FunctionDef("ts_delay",  ["expression", "number"], "Value d days ago (lag)", "time_series"),
    "ts_corr":   FunctionDef("ts_corr",   ["expression", "expression", "number"],
                             "Rolling Pearson corr over d days", "time_series"),
    "ts_cov":    FunctionDef("ts_cov",    ["expression", "expression", "number"],
                             "Rolling covariance over d days", "time_series"),
    "ts_prod":   FunctionDef("ts_prod",   ["expression", "number"],
                             "Rolling product over d days (cumulative return)", "time_series"),
    "ts_quantile": FunctionDef("ts_quantile", ["expression", "number", "number"],
                               "q-th quantile over d days (q in [0,1])", "time_series"),

    # ---- Regression family (added per quant review: critical for real factors) ----
    "ts_slope":     FunctionDef("ts_slope",     ["expression", "number"], "Linear regression slope over d days", "time_series"),
    "ts_residual":  FunctionDef("ts_residual",  ["expression", "number"], "Regression residual over d days", "time_series"),
    "ts_r2":        FunctionDef("ts_r2",        ["expression", "number"], "Regression R² over d days", "time_series"),
    "ts_beta":      FunctionDef("ts_beta",      ["expression", "expression", "number"],
                                "Rolling β of expr1 on expr2 over d days", "time_series"),
    "ts_autocorr":  FunctionDef("ts_autocorr",  ["expression", "number", "number"],
                                "Autocorrelation at lag over d-day window", "time_series"),

    # ---- Exponential / weighted operators ----
    "ts_ema": FunctionDef("ts_ema", ["expression", "number"], "Exponential moving average (α = 2/(span+1))", "time_series"),
    "ts_halflife": FunctionDef("ts_halflife", ["expression", "number"],
                               "EMA parameterized by half-life in days", "time_series"),

    # ---- Path-dependent operators ----
    "ts_drawdown": FunctionDef("ts_drawdown", ["expression", "number"],
                               "Rolling max drawdown over d days", "time_series"),
    "ts_argmax":   FunctionDef("ts_argmax",   ["expression", "number"],
                               "Days since rolling max (timing of peak)", "time_series"),

    # ---- Technical indicators ----
    "rsi":   FunctionDef("rsi",   ["expression", "number"],
                         "RSI(close, 14): Relative Strength Index over d days", "time_series"),
    "macd":  FunctionDef("macd",  ["expression", "number", "number", "number"],
                         "MACD signal line: MACD(fast=12, slow=26, signal=9)", "time_series"),
    "bband": FunctionDef("bband", ["expression", "number", "number"],
                         "Bollinger %b = (price - lower) / (upper - lower)", "time_series"),

    # ---- Cross-sectional operators (across stocks on a single day) ----
    "rank":   FunctionDef("rank",   ["expression"], "Cross-sectional percentile rank [0, 1]", "cross_sectional"),
    "zscore": FunctionDef("zscore", ["expression"], "Cross-sectional z-score", "cross_sectional"),
    "scale":  FunctionDef("scale",  ["expression", "number"], "Scale values to [0, a]", "cross_sectional"),
    "demean": FunctionDef("demean", ["expression"], "Subtract cross-sectional mean", "cross_sectional"),

    # ---- Group operators (added per quant review: non-negotiable) ----
    "group_rank":   FunctionDef("group_rank",   ["expression", "expression"],
                                "Rank within each group (2nd arg = grouping variable)", "cross_sectional"),
    "group_zscore": FunctionDef("group_zscore", ["expression", "expression"],
                                "Z-score within each group", "cross_sectional"),
    "group_demean": FunctionDef("group_demean", ["expression", "expression"],
                                "Remove group mean (industry neutralization)", "cross_sectional"),

    # ---- Robust statistics ----
    "winsorize": FunctionDef("winsorize", ["expression", "number", "number"],
                             "Clip at [lower, upper] quantiles (typically 0.01, 0.99)", "cross_sectional"),
    "neutralize": FunctionDef("neutralize", ["expression", "expression"],
                              "Residualize expr1 against expr2 cross-sectionally", "cross_sectional"),
}

# ---- Recognized variable names ----
BUILTIN_VARIABLES = {
    # Price / volume
    "open", "high", "low", "close", "volume", "vwap", "amount", "turnover_rate",
    # Returns (daily forward, backward, multi-horizon)
    "returns", "ret_1d", "ret_5d", "ret_20d",
    # Fundamentals (added per quant review)
    "market_cap", "pe_ratio", "pb_ratio", "roe", "eps",
    "dividend_yield", "bm_ratio",
    # Chinese market specific
    "adj_factor",      # 复权因子 — price adjustment for corporate actions
    "limit_up",        # 1 if at daily limit up, 0 otherwise
    "limit_down",      # 1 if at daily limit down, 0 otherwise
    "suspension",      # 1 if suspended, 0 otherwise
    "industry",        # Sector/industry code (for group ops)
}

ALLOWED_NAMES = set(BUILTIN_FUNCTIONS.keys()) | BUILTIN_VARIABLES
