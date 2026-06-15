"""Factor expression → LaTeX formula renderer.

Converts AlphaCraft function-call syntax to readable mathematical notation.
Used by the dashboard to display factor formulas with proper math rendering.

Supports: Streamlit's st.latex() and Plotly's LaTeX via MathJax.
"""

from alphacraft.expression.nodes import Node, VarNode, NumberNode, FunctionNode
from alphacraft.expression.parser import ExpressionParser

__all__ = ["to_latex", "to_readable", "get_explanation"]

# LaTeX symbols for variables
_VAR_SYMBOLS = {
    "open": "O_t", "high": "H_t", "low": "L_t", "close": "P_t",
    "volume": "V_t", "vwap": "P_t^{\\text{vwap}}", "amount": "A_t",
    "turnover_rate": "\\tau_t",
    "returns": "r_t", "ret_1d": "r_{t,1d}", "ret_5d": "r_{t,5d}", "ret_20d": "r_{t,20d}",
    "market_cap": "M_t", "pe_ratio": "\\text{PE}_t", "pb_ratio": "\\text{PB}_t",
    "roe": "\\text{ROE}_t", "eps": "\\text{EPS}_t",
    "dividend_yield": "\\text{DY}_t", "bm_ratio": "\\text{BM}_t",
    "adj_factor": "f_t^{\\text{adj}}", "industry": "I_i",
    "limit_up": "\\mathbb{1}_{\\text{limit up}}", "limit_down": "\\mathbb{1}_{\\text{limit down}}",
    "suspension": "\\mathbb{1}_{\\text{susp}}",
}

_FUNC_LATEX = {
    "abs": "|{0}|", "log": "\\ln({0})", "sign": "\\text{sgn}({0})",
    "neg": "-{0}", "rsqrt": "1/\\sqrt{{{0}}}",
    "add": "{0}+{1}", "sub": "{0}-{1}", "mul": "{0}\\cdot{1}",
    "div": "\\frac{{{0}}}{{{1}}}", "pow": "{0}^{{{1}}}",
    "max": "\\max({0},{1})", "min": "\\min({0},{1})",
    "ts_mean": "\\text{SMA}_{{{1}}}({0})",
    "ts_std": "\\sigma_{{{1}}}({0})",
    "ts_sum": "\\sum_{{\\tau=t-{1}+1}}^{{t}} {0}_\\tau",
    "ts_min": "\\min_{{{1}}}({0})",
    "ts_max": "\\max_{{{1}}}({0})",
    "ts_delta": "{0}_t - {0}_{{t-{1}}}",
    "ts_pct": "\\frac{{{0}_t - {0}_{{t-{1}}}}}{{{0}_{{t-{1}}}}}",
    "ts_corr": "\\rho_{{{2}}}({0},{1})",
    "ts_cov": "\\text{Cov}_{{{2}}}({0},{1})",
    "ts_zscore": "\\frac{{{0}-\\text{SMA}_{{{2}}}({0})}}{{\\sigma_{{{2}}}({0})}}",
    "ts_delay": "{0}_{{t-{1}}}",
    "ts_rank": "\\text{Rank}_{{{1}}}({0})",
    "ts_median": "\\text{Med}_{{{1}}}({0})",
    "ts_skew": "\\text{Skew}_{{{1}}}({0})",
    "ts_kurt": "\\text{Kurt}_{{{1}}}({0})",
    "ts_ema": "\\text{EMA}_{{{1}}}({0})",
    "ts_halflife": "\\text{EMA}_{{\\tau={1}}}({0})",
    "ts_slope": "\\beta_{{1}}({0})",
    "ts_residual": "\\varepsilon_{{1}}({0})",
    "ts_r2": "R^2_{{1}}({0})",
    "ts_beta": "\\beta_{{{2}}}({0},{1})",
    "ts_autocorr": "\\rho_{{{2}}}({0},{0}_{{t-{1}}})",
    "ts_prod": "\\prod_{{\\tau=t-{1}+1}}^{{t}} {0}_\\tau",
    "ts_quantile": "Q_{{{1}}}^{{({2})}}({0})",
    "ts_drawdown": "\\text{DD}_{{{1}}}({0})",
    "ts_argmax": "\\argmax_{{1}}({0})",
    "rsi": "\\text{RSI}_{{{1}}}({0})",
    "macd": "\\text{MACD}_{{{1},{2}}}({0})",
    "bband": "\\%B_{{{1},{2}}}({0})",
    "rank": "\\text{rank}({0})",
    "zscore": "z({0})",
    "scale": "\\text{scale}_{{{1}}}({0})",
    "demean": "{0}-\\bar{{{0}}}",
    "group_rank": "\\text{rank}_{{{1}}}({0})",
    "group_zscore": "z_{{{1}}}({0})",
    "group_demean": "{0}-\\bar{{{0}}}^{{{1}}}",
    "winsorize": "\\text{winsor}_{{{1},{2}}}({0})",
    "neutralize": "\\text{resid}({0}\\sim{1})",
}


def to_latex(expression: str | Node) -> str:
    """Convert a factor expression to LaTeX math.

    >>> to_latex("rank(ts_delta(close, 5))")
    '\\\\text{rank}(P_t - P_{t-5})'
    """
    if isinstance(expression, str):
        try:
            expression = ExpressionParser().parse(expression)
        except Exception:
            return expression

    return _node_to_latex(expression)


def _node_to_latex(node: Node) -> str:
    if isinstance(node, VarNode):
        return _VAR_SYMBOLS.get(node.name, node.name)
    if isinstance(node, NumberNode):
        if node.value == int(node.value):
            return str(int(node.value))
        return f"{node.value:.4g}"
    if isinstance(node, FunctionNode):
        child_latex = [_node_to_latex(c) for c in node.args]
        template = _FUNC_LATEX.get(node.name)
        if template:
            try:
                return template.format(*child_latex)
            except (IndexError, KeyError):
                pass
        return f"\\text{{{node.name}}}({','.join(child_latex)})"
    return str(node)


def to_readable(expression: str) -> str:
    """Convert expression to a one-line readable description."""
    try:
        node = ExpressionParser().parse(expression)
    except Exception:
        return expression

    latex = to_latex(node)
    # Remove \text{rank} wrapper for display
    if latex.startswith("\\text{rank}(") and latex.endswith(")"):
        inner = latex[len("\\text{rank}("):-1]
        return f"Cross-sectional rank of: {inner}"
    return latex


def get_explanation(expression: str) -> str:
    """Generate a human-readable explanation of what the factor does."""
    try:
        node = ExpressionParser().parse(expression)
        vars_used = _extract_vars(node)
        funcs = _extract_funcs(node)

        parts = []
        if "ts_delta" in funcs:
            parts.append("measures price change")
        if "ts_pct" in funcs:
            parts.append("measures percentage return")
        if "ts_mean" in funcs or "ts_ema" in funcs:
            parts.append("smoothed with moving average")
        if "ts_zscore" in funcs:
            parts.append("normalized to z-score")
        if "ts_slope" in funcs:
            parts.append("captures trend strength via regression slope")
        if "ts_beta" in funcs:
            parts.append("measures sensitivity to benchmark")
        if "rank" in funcs:
            parts.append("cross-sectionally ranked [0,1]")
        if "zscore" in funcs:
            parts.append("cross-sectionally standardized")
        if "group_demean" in funcs or "neutralize" in funcs:
            parts.append("sector/size neutralized")
        if "winsorize" in funcs:
            parts.append("outlier-protected")
        if "volume" in vars_used or "amount" in vars_used:
            parts.append("incorporating volume/turnover")
        if "market_cap" in vars_used or "pe_ratio" in vars_used:
            parts.append("using fundamental data")

        if parts:
            return "; ".join(parts) + "."
        return "Custom alpha factor expression."

    except Exception:
        return "Custom alpha factor expression."


def _extract_vars(node: Node) -> set[str]:
    acc = set()
    _walk_v(node, acc)
    return acc


def _extract_funcs(node: Node) -> set[str]:
    acc = set()
    _walk_f(node, acc)
    return acc


def _walk_v(node: Node, acc: set[str]) -> None:
    if isinstance(node, VarNode):
        acc.add(node.name)
    for c in node.children():
        _walk_v(c, acc)


def _walk_f(node: Node, acc: set[str]) -> None:
    if isinstance(node, FunctionNode):
        acc.add(node.name)
    for c in node.children():
        _walk_f(c, acc)
