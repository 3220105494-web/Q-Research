"""Streamlit UI formatting utilities — number formatting, chart generation."""
from __future__ import annotations

import plotly.graph_objects as go


def fmt_pct(value: float | None, decimals: int = 2) -> str:
    """Format a value as percentage."""
    if value is None:
        return "N/A"
    return f"{value * 100:.{decimals}f}%"


def fmt_number(value: float | None, decimals: int = 4) -> str:
    """Format a number with consistent precision."""
    if value is None:
        return "N/A"
    return f"{value:.{decimals}f}"


def chart_daily_ic(dates: list, ic_values: list[float], title: str = "Daily IC") -> go.Figure:
    """Generate a Daily IC chart with clear axis labels."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dates, y=ic_values, mode="lines", name="IC"))
    fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)
    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Information Coefficient",
        showlegend=False,
        height=400,
    )
    return fig


def chart_nav(dates: list, nav_values: list[float], title: str = "NAV") -> go.Figure:
    """Generate a NAV chart with clear labeling."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dates, y=nav_values, mode="lines", name="NAV", fill="tozeroy"))
    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Net Asset Value",
        height=400,
    )
    return fig


def chart_quantile_returns(
    quantile_labels: list[str],
    returns: list[float],
    title: str = "Quantile Returns",
) -> go.Figure:
    """Generate a quantile return bar chart."""
    colors = ["red" if r < 0 else "green" for r in returns]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=quantile_labels, y=returns, marker_color=colors))
    fig.update_layout(
        title=title,
        xaxis_title="Quantile",
        yaxis_title="Return",
        height=400,
    )
    return fig
