"""Fixed baseline factors in canonical DSL. Never changed based on Test results."""
from __future__ import annotations

BASELINES = {
    "reversal_5d": {
        "name": "5-day Short-term Reversal",
        "expression": "NEG(CS_RANK(RETURN(CLOSE_ADJ,5)))",
        "expected_direction": "positive",
        "largest_window": 5,
        "complexity": 4,
        "rationale": "Stocks that declined over 5 days tend to rebound in the short term.",
    },
    "momentum_20d": {
        "name": "20-day Momentum",
        "expression": "CS_RANK(RETURN(CLOSE_ADJ,20))",
        "expected_direction": "positive",
        "largest_window": 20,
        "complexity": 3,
        "rationale": "Stocks with strong recent performance tend to continue trending.",
    },
    "volatility_20d": {
        "name": "20-day Volatility",
        "expression": "NEG(CS_RANK(TS_STD(RETURN(CLOSE_ADJ,1),20)))",
        "expected_direction": "positive",
        "largest_window": 20,
        "complexity": 6,
        "rationale": "Low-volatility stocks tend to outperform on a risk-adjusted basis.",
    },
    "volume_price_corr_10d": {
        "name": "Volume-Price Correlation",
        "expression": "NEG(CS_RANK(TS_CORR(CS_RANK(VOLUME),CS_RANK(CLOSE_ADJ),10)))",
        "expected_direction": "positive",
        "largest_window": 10,
        "complexity": 7,
        "rationale": "Stocks where volume and price diverge may signal information asymmetry.",
    },
}
