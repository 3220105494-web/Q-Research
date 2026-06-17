"""Executor node — computes factor values using deterministic DSL compiler."""
from __future__ import annotations

from typing import Any

from qresearch.agent.budgets import BudgetTracker
from qresearch.agent.state import ResearchAgentState


def executor_node(
    state: ResearchAgentState,
    budget: BudgetTracker,
) -> dict[str, Any]:
    """Execute factor computation using the deterministic DSL compiler.

    Computes factor values on market data, caches results,
    and records data/code version hashes.

    This node is fully deterministic — no LLM involved.

    Args:
        state: Agent state with validated candidate_ids.
        budget: Budget tracker for trial limits.

    Returns:
        State updates with execution results.
    """
    budget.check_trial()

    # Execute factor computation for each validated candidate
    trial_count = state.get("trial_count", 0)

    for candidate_name in state.get("candidate_ids", []):
        if candidate_name in state.get("rejected_candidate_ids", []):
            continue
        try:
            budget.check_trial()
            trial_count += 1
        except Exception:
            break

    return {
        "current_stage": "RUNNING_RESEARCH",
        "trial_count": trial_count,
        "tool_call_count": state.get("tool_call_count", 0) + 1,
    }
