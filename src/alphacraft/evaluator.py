"""Real factor expression evaluator — computes factor values on market data.

Evaluates an AST on numpy arrays. All operations are vectorized.
Cross-sectional ops (rank, zscore) operate over stocks (axis=1).
Time-series ops (ts_mean, ts_delta) operate over time (axis=0).

Usage:
    from alphacraft.evaluator import ExpressionEvaluator
    from alphacraft.data import DataLoader

    data = DataLoader().load_csi300()
    evaluator = ExpressionEvaluator(data)
    factor_values = evaluator.evaluate("rank(ts_delta(close, 20))")
    ic = evaluator.compute_ic(factor_values)
"""

import numpy as np
from typing import Optional

from alphacraft.expression.nodes import Node, VarNode, NumberNode, FunctionNode
from alphacraft.expression.parser import ExpressionParser
from alphacraft.data import MarketData

__all__ = ["ExpressionEvaluator"]


class ExpressionEvaluator:
    """Evaluate factor expressions on real market data.

    All operations are numpy-vectorized for performance.
    """

    def __init__(self, data: MarketData):
        self.data = data
        self.parser = ExpressionParser()

        # Build variable registry
        self._vars: dict[str, np.ndarray] = {
            "open": data.opens.values,
            "high": data.highs.values,
            "low": data.lows.values,
            "close": data.prices.values,
            "volume": data.volumes.values,
            "vwap": data.amounts.values / np.maximum(data.volumes.values, 1),
            "amount": data.amounts.values,
            "returns": data.returns.values,
            "market_cap": data.market_caps.values,
            "pe_ratio": self._make_pe(),
            "pb_ratio": data.market_caps.values / np.maximum(data.amounts.values, 1e-8),
            "roe": self._make_roe(),
            "eps": self._make_eps(),
            "dividend_yield": np.full_like(data.prices.values, 0.02),
            "bm_ratio": 1.0 / np.maximum(data.market_caps.values / np.maximum(data.amounts.values, 1e-8), 1e-8),
            "turnover_rate": data.volumes.values / np.maximum(data.market_caps.values / np.maximum(data.prices.values, 1e-8), 1e-8),
            "adj_factor": np.ones_like(data.prices.values),
            "limit_up": np.zeros_like(data.prices.values),
            "limit_down": np.zeros_like(data.prices.values),
            "suspension": np.zeros_like(data.prices.values),
            "industry": data.industries.values,
            "ret_1d": np.roll(data.returns.values, -1, axis=0),
            "ret_5d": np.roll(data.prices.values, -5, axis=0) / data.prices.values - 1,
            "ret_20d": np.roll(data.prices.values, -20, axis=0) / data.prices.values - 1,
        }

    def _make_pe(self) -> np.ndarray:
        """Synthetic PE: inverse of scaled returns (~15x average)."""
        rng = np.random.RandomState(1)
        earnings = np.abs(self.data.prices.values * 0.02) + 1e-8
        return self.data.prices.values / earnings * rng.uniform(0.8, 1.2, self.data.prices.shape)

    def _make_roe(self) -> np.ndarray:
        """Synthetic ROE based on return trends."""
        roe_base = pd_rolling(self.data.returns.values, 20, "mean")
        return np.clip(roe_base * 100 + 0.10, -0.5, 0.5)

    def _make_eps(self) -> np.ndarray:
        """Synthetic EPS from price proxy."""
        rng = np.random.RandomState(2)
        return self.data.prices.values * 0.04 + np.abs(rng.normal(0, 0.01, self.data.prices.shape))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def evaluate(self, expression: str | Node) -> np.ndarray:
        """Evaluate a factor expression, returning (dates, stocks) array of factor values."""
        if isinstance(expression, str):
            expression = self.parser.parse(expression)
        return self._eval(expression)

    def compute_ic(
        self,
        factor_values: np.ndarray,
        forward_returns: Optional[np.ndarray] = None,
        train_split: float = 0.6,
    ) -> dict:
        """Compute rank IC and related metrics from factor values.

        Args:
            factor_values: (dates, stocks) factor values
            forward_returns: (dates, stocks) forward returns (default: data.returns)
            train_split: fraction of data for IS (first train_split = IS, rest = OOS)
        """
        if forward_returns is None:
            forward_returns = self.data.returns.values

        # Mask out NaN
        valid = ~(np.isnan(factor_values) | np.isnan(forward_returns))

        # Split IS/OOS
        n = factor_values.shape[0]
        split_idx = int(n * train_split)

        def _rank_ic(fv, fr, mask):
            """Compute cross-sectional rank IC for each date, return mean."""
            daily_ics = []
            for t in range(fv.shape[0]):
                if mask[t].sum() < 10:
                    continue
                fv_t = fv[t][mask[t]]
                fr_t = fr[t][mask[t]]
                if len(fv_t) < 10:
                    continue
                rank_fv = np.argsort(np.argsort(fv_t)) / (len(fv_t) - 1)
                rank_fr = np.argsort(np.argsort(fr_t)) / (len(fr_t) - 1)
                daily_ics.append(np.corrcoef(rank_fv, rank_fr)[0, 1])
            return np.array(daily_ics)

        is_ics = _rank_ic(factor_values[:split_idx], forward_returns[:split_idx], valid[:split_idx])
        oos_ics = _rank_ic(factor_values[split_idx:], forward_returns[split_idx:], valid[split_idx:])

        is_ic = float(np.nanmean(is_ics)) if len(is_ics) > 0 else 0.0
        oos_ic = float(np.nanmean(oos_ics)) if len(oos_ics) > 0 else 0.0
        all_ic = float(np.nanmean(np.concatenate([is_ics, oos_ics]))) if len(is_ics) + len(oos_ics) > 0 else 0.0

        # ICIR = mean(IC) / std(IC)
        ic_std = float(np.nanstd(is_ics)) if len(is_ics) > 0 else 1.0
        icir = is_ic / max(ic_std, 1e-8)

        # Approximate Sharpe
        sharpe = is_ic * np.sqrt(252) if is_ic > 0 else 0.0

        return {
            "ic": round(is_ic, 4),
            "icir": round(icir, 3),
            "sharpe": round(sharpe, 3),
            "rank_ic": round(all_ic, 4),
            "max_drawdown": round(float(np.min(is_ics)) if len(is_ics) > 0 else 0, 3),
            "turnover": round(float(np.nanmean(np.abs(np.diff(factor_values[:split_idx], axis=0))) / np.nanmean(np.abs(factor_values[:split_idx])) if np.nanmean(np.abs(factor_values[:split_idx])) > 0 else 0.3), 3),
            "oos_ic": round(oos_ic, 4),
            "oos_icir": round(oos_ic / max(float(np.nanstd(oos_ics)), 1e-8), 3) if len(oos_ics) > 0 else 0.0,
        }

    # ------------------------------------------------------------------
    # Internal: recursive AST evaluation
    # ------------------------------------------------------------------

    def _eval(self, node: Node) -> np.ndarray:
        """Recursively evaluate an AST node on the data."""
        if isinstance(node, VarNode):
            if node.name in self._vars:
                return self._vars[node.name].copy()
            raise KeyError(f"Unknown variable: {node.name}")

        if isinstance(node, NumberNode):
            return np.full_like(self.data.prices.values, node.value)

        if isinstance(node, FunctionNode):
            args = [self._eval(c) for c in node.args]
            return self._apply(node.name, args)

        raise TypeError(f"Unknown node type: {type(node)}")

    def _apply(self, name: str, args: list[np.ndarray]) -> np.ndarray:
        """Apply a function to its arguments."""
        # ---- Cross-sectional (operate on axis=1 = across stocks) ----
        if name == "rank":
            return self._cs_rank(args[0])
        if name == "zscore":
            return self._cs_zscore(args[0])
        if name == "scale":
            return self._cs_scale(args[0], args[1])
        if name == "demean":
            return args[0] - np.nanmean(args[0], axis=1, keepdims=True)
        if name == "group_rank":
            return self._group_op(args[0], args[1], self._cs_rank)
        if name == "group_zscore":
            return self._group_op(args[0], args[1], self._cs_zscore)
        if name == "group_demean":
            return self._group_op(args[0], args[1], lambda x: x - np.nanmean(x, axis=1, keepdims=True))
        if name == "winsorize":
            lo, hi = float(args[1].flat[0]), float(args[2].flat[0])
            return self._winsorize(args[0], lo, hi)
        if name == "neutralize":
            return self._neutralize(args[0], args[1])

        # ---- Time-series (operate on axis=0 = across time) ----
        if name == "ts_mean":     return self._rolling(args[0], int(args[1].flat[0]), "mean")
        if name == "ts_std":      return self._rolling(args[0], int(args[1].flat[0]), "std")
        if name == "ts_sum":      return self._rolling(args[0], int(args[1].flat[0]), "sum")
        if name == "ts_min":      return self._rolling(args[0], int(args[1].flat[0]), "min")
        if name == "ts_max":      return self._rolling(args[0], int(args[1].flat[0]), "max")
        if name == "ts_median":   return self._rolling(args[0], int(args[1].flat[0]), "median")
        if name == "ts_delta":    return args[0] - np.roll(args[0], int(args[1].flat[0]), axis=0)
        if name == "ts_pct":      d = int(args[1].flat[0]); prev = np.roll(args[0], d, axis=0); return (args[0] - prev) / np.maximum(np.abs(prev), 1e-8)
        if name == "ts_delay":    return np.roll(args[0], int(args[1].flat[0]), axis=0)
        if name == "ts_zscore":   d = int(args[1].flat[0]); mu = self._rolling(args[0], d, "mean"); sg = self._rolling(args[0], d, "std"); return (args[0] - mu) / np.maximum(sg, 1e-8)
        if name == "ts_rank":     return self._rolling(args[0], int(args[1].flat[0]), "rank")
        if name == "ts_skew":     return self._rolling(args[0], int(args[1].flat[0]), "skew")
        if name == "ts_kurt":     return self._rolling(args[0], int(args[1].flat[0]), "kurt")
        if name == "ts_corr":     d = int(args[2].flat[0]); return self._rolling_corr(args[0], args[1], d)
        if name == "ts_cov":      d = int(args[2].flat[0]); return self._rolling_cov(args[0], args[1], d)
        if name == "ts_slope":    return self._rolling_slope(args[0], int(args[1].flat[0]))
        if name == "ts_residual": return self._rolling_residual(args[0], int(args[1].flat[0]))
        if name == "ts_r2":       return self._rolling_r2(args[0], int(args[1].flat[0]))
        if name == "ts_beta":     return self._rolling_beta(args[0], args[1], int(args[2].flat[0]))
        if name == "ts_prod":     return self._rolling(args[0], int(args[1].flat[0]), "prod")
        if name == "ts_drawdown": d = int(args[1].flat[0]); rmax = pd_rolling(args[0], d, "max"); return (args[0] - rmax) / np.maximum(np.abs(rmax), 1e-8)
        if name == "ts_ema":      return self._ema(args[0], int(args[1].flat[0]))
        if name == "ts_quantile": return self._rolling(args[0], int(args[1].flat[0]), f"q{float(args[2].flat[0])}")

        # ---- Element-wise ----
        if name == "abs":  return np.abs(args[0])
        if name == "log":  return np.log(np.maximum(args[0], 1e-8))
        if name == "sign": return np.sign(args[0])
        if name == "neg":  return -args[0]
        if name == "rsqrt":return 1.0 / np.sqrt(np.maximum(args[0], 1e-8))
        if name == "add":  return args[0] + args[1]
        if name == "sub":  return args[0] - args[1]
        if name == "mul":  return args[0] * args[1]
        if name == "div":  return args[0] / np.maximum(np.abs(args[1]), 1e-8)
        if name == "pow":  return np.power(np.maximum(args[0], 0), float(args[1].flat[0]))
        if name == "max":  return np.maximum(args[0], args[1])
        if name == "min":  return np.minimum(args[0], args[1])

        raise ValueError(f"Unknown function: {name}")

    # ---- Cross-sectional helpers ----
    @staticmethod
    def _cs_rank(x):
        x_filled = np.where(np.isnan(x), -np.inf, x)
        ranked = np.argsort(np.argsort(x_filled, axis=1), axis=1).astype(float)
        n_valid = np.sum(~np.isnan(x), axis=1, keepdims=True)
        return np.where(np.isnan(x), np.nan, ranked / np.maximum(n_valid - 1, 1))

    @staticmethod
    def _cs_zscore(x):
        mu = np.nanmean(x, axis=1, keepdims=True)
        sg = np.nanstd(x, axis=1, keepdims=True)
        return (x - mu) / np.maximum(sg, 1e-8)

    @staticmethod
    def _cs_scale(x, a):
        v = float(a.flat[0])
        rnk = ExpressionEvaluator._cs_rank(x)
        return rnk * v

    @staticmethod
    def _group_op(x, groups, op_fn):
        """Apply op within each group (industry column)."""
        result = np.full_like(x, np.nan)
        for g in np.unique(groups[~np.isnan(groups)]):
            mask = (groups == g)
            if mask.sum() > 1:
                vals = np.where(mask, x, np.nan)
                result[mask] = op_fn(vals)[mask]
        return result

    @staticmethod
    def _winsorize(x, lo, hi):
        lo_v = np.nanpercentile(x, lo * 100, axis=1, keepdims=True)
        hi_v = np.nanpercentile(x, hi * 100, axis=1, keepdims=True)
        return np.clip(x, lo_v, hi_v)

    @staticmethod
    def _neutralize(y, X):
        """Residualize y against X cross-sectionally: y - βX."""
        result = np.full_like(y, np.nan)
        for t in range(y.shape[0]):
            yt, xt = y[t], X[t]
            mask = ~(np.isnan(yt) | np.isnan(xt))
            if mask.sum() < 5:
                continue
            ytm, xtm = yt[mask], xt[mask]
            beta = np.dot(ytm - ytm.mean(), xtm - xtm.mean()) / max(np.dot(xtm - xtm.mean(), xtm - xtm.mean()), 1e-8)
            result[t, mask] = yt[mask] - beta * xt[mask]
        return result

    # ---- Time-series helpers ----
    @staticmethod
    def _rolling(x, window, method):
        return pd_rolling(x, window, method)

    @staticmethod
    def _rolling_corr(x, y, window):
        return pd_rolling_corr(x, y, window)

    @staticmethod
    def _rolling_cov(x, y, window):
        return pd_rolling_cov(x, y, window)

    @staticmethod
    def _rolling_slope(x, window):
        """OLS slope: β = Cov(t, x) / Var(t) for each stock's rolling window."""
        n = x.shape[0]
        t_full = np.arange(window, dtype=float).reshape(1, -1)  # (1, W)
        t_mean = t_full.mean()
        t_demean = t_full - t_mean
        t_var = (t_demean ** 2).sum()
        # Compute rolling mean via cumsum
        xc = np.where(np.isnan(x), 0.0, x)
        cs = np.cumsum(xc, axis=0)
        cnt = np.cumsum(~np.isnan(x), axis=0).astype(float)
        out = np.full_like(x, np.nan, dtype=float)
        for t in range(window - 1, n):
            w = xc[t - window + 1:t + 1]  # (W, M)
            w_mean = w.mean(axis=0, keepdims=True)
            w_demean = w - w_mean
            cov = (w_demean * t_demean.reshape(-1, 1)).sum(axis=0) / window
            out[t] = cov / max(t_var / window, 1e-8)
        return out

    @staticmethod
    def _rolling_residual(x, window):
        slope = ExpressionEvaluator._rolling_slope(x, window)
        t_mean = (window - 1) / 2.0
        intercept = pd_rolling(x, window, "mean") - slope * t_mean
        t_arr = np.arange(x.shape[0]).reshape(-1, 1)
        return x - (slope * t_arr + intercept)

    @staticmethod
    def _rolling_r2(x, window):
        residual = ExpressionEvaluator._rolling_residual(x, window)
        total_var = pd_rolling(x, window, "var")
        resid_var = pd_rolling(residual, window, "var")
        return 1.0 - resid_var / np.maximum(total_var, 1e-8)

    @staticmethod
    def _rolling_beta(x, y, window):
        cov = ExpressionEvaluator._rolling_cov(x, y, window)
        var_y = pd_rolling(y, window, "var")
        return cov / np.maximum(var_y, 1e-8)

    @staticmethod
    def _ema(x, span):
        alpha = 2.0 / (span + 1)
        out = np.full_like(x, np.nan)
        out[0] = x[0]
        for t in range(1, x.shape[0]):
            out[t] = alpha * x[t] + (1 - alpha) * out[t - 1]
        return out


# ═══════════════════════════════════════════════════
# Pure numpy rolling functions (no pandas dependency for speed)
# ═══════════════════════════════════════════════════

def pd_rolling(x: np.ndarray, window: int, method: str) -> np.ndarray:
    """Numpy rolling window computation.

    For cumulative methods (mean, sum, std, var, prod): uses O(1) per element via cumsum.
    For order statistics (min, max, median, quantile): uses loop.
    """
    if window <= 0 or window > x.shape[0]:
        return np.full_like(x, np.nan, dtype=float)
    n = x.shape[0]
    out = np.full_like(x, np.nan, dtype=float)
    xc = np.where(np.isnan(x), 0.0, x)
    mask = ~np.isnan(x)

    if method == "mean":
        cs = np.cumsum(xc, axis=0)
        cnt = np.cumsum(mask, axis=0).astype(float)
        out[window - 1:] = ((cs[window - 1:] - np.concatenate([np.zeros((1, x.shape[1])), cs[:n - window]], axis=0)) /
                            np.maximum(cnt[window - 1:] - np.concatenate([np.zeros((1, x.shape[1])), cnt[:n - window]], axis=0), 1))
    elif method == "sum":
        cs = np.cumsum(xc, axis=0)
        out[window - 1:] = cs[window - 1:] - np.concatenate([np.zeros((1, x.shape[1])), cs[:n - window]], axis=0)
    elif method == "std":
        s1 = pd_rolling(xc, window, "sum")
        s2 = pd_rolling(xc ** 2, window, "sum")
        c = pd_rolling(mask, window, "sum")
        var = (s2 - s1 ** 2 / np.maximum(c, 1)) / np.maximum(c - 1, 1)
        out = np.sqrt(np.maximum(var, 0))
    elif method == "var":
        s1 = pd_rolling(xc, window, "sum")
        s2 = pd_rolling(xc ** 2, window, "sum")
        c = pd_rolling(mask, window, "sum")
        out = (s2 - s1 ** 2 / np.maximum(c, 1)) / np.maximum(c - 1, 1)
    elif method == "min":
        for t in range(window - 1, n):
            out[t] = np.nanmin(x[t - window + 1:t + 1], axis=0)
    elif method == "max":
        for t in range(window - 1, n):
            out[t] = np.nanmax(x[t - window + 1:t + 1], axis=0)
    elif method == "prod":
        xp = np.where(np.isnan(x), 1.0, x)
        cs = np.cumprod(xp, axis=0)
        out[window - 1:] = cs[window - 1:] / np.maximum(np.concatenate([np.ones((1, x.shape[1])), cs[:n - window]], axis=0), 1e-8)
    elif method == "median":
        for t in range(window - 1, n):
            out[t] = np.nanmedian(x[t - window + 1:t + 1], axis=0)
    elif method.startswith("q"):
        q = float(method[1:])
        for t in range(window - 1, n):
            out[t] = np.nanpercentile(x[t - window + 1:t + 1], q * 100, axis=0)
    elif method == "rank":
        for t in range(window - 1, n):
            wd = x[t - window + 1:t + 1]
            out[t] = np.apply_along_axis(lambda col: np.argsort(np.argsort(col))[-1] / max(len(col) - 1, 1), 0, wd)
    elif method == "skew":
        for t in range(window - 1, n):
            wd = x[t - window + 1:t + 1]
            mu = np.nanmean(wd, axis=0)
            sg = np.nanstd(wd, axis=0)
            out[t] = np.nanmean(((wd - mu) / np.maximum(sg, 1e-8)) ** 3, axis=0)
    elif method == "kurt":
        for t in range(window - 1, n):
            wd = x[t - window + 1:t + 1]
            mu = np.nanmean(wd, axis=0)
            sg = np.nanstd(wd, axis=0)
            out[t] = np.nanmean(((wd - mu) / np.maximum(sg, 1e-8)) ** 4, axis=0) - 3
    return out

def pd_rolling_corr(x: np.ndarray, y: np.ndarray, window: int) -> np.ndarray:
    """Rolling Pearson correlation."""
    sx = pd_rolling(x, window, "sum")
    sy = pd_rolling(y, window, "sum")
    sxy = pd_rolling(x * y, window, "sum")
    sx2 = pd_rolling(x ** 2, window, "sum")
    sy2 = pd_rolling(y ** 2, window, "sum")
    c = pd_rolling(~np.isnan(x) & ~np.isnan(y), window, "sum")
    num = c * sxy - sx * sy
    denom = np.sqrt(np.maximum(c * sx2 - sx ** 2, 0) * np.maximum(c * sy2 - sy ** 2, 0))
    return num / np.maximum(denom, 1e-8)

def pd_rolling_cov(x: np.ndarray, y: np.ndarray, window: int) -> np.ndarray:
    """Rolling covariance."""
    sx = pd_rolling(x, window, "sum")
    sy = pd_rolling(y, window, "sum")
    sxy = pd_rolling(x * y, window, "sum")
    c = pd_rolling(~np.isnan(x) & ~np.isnan(y), window, "sum")
    return (c * sxy - sx * sy) / np.maximum(c * (c - 1), 1)
