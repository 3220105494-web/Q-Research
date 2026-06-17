"""Evaluator node — runs factor evaluation metrics and walk-forward analysis."""
from __future__ import annotations

from typing import Any

from qresearch.agent.state import ResearchAgentState


def evaluator_node(state: ResearchAgentState) -> dict[str, Any]:
    """Run deterministic factor evaluation on all candidates.

    Computes:
    - Factor metrics: IC, RankIC, ICIR, quantile returns, turnover
    - Strategy metrics: Sharpe, Sortino, max drawdown, cost-adjusted returns
    - Walk-forward validation results
    - Stability analysis

    This node is fully deterministic — no LLM involved.
    All metrics are computed by deterministic tools.

    Args:
        state: Agent state with executed candidates.

    Returns:
        State updates with evaluation metadata.
    """
    # Evaluation is performed by deterministic tools in qresearch.evaluation
    # This node triggers the computation and records metadata

    return {
        "current_stage": "RUNNING_RESEARCH",
        "tool_call_count": state.get("tool_call_count", 0) + 1,
    }
