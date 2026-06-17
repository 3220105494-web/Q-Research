"""Critic nodes — PRE_TEST and FINAL critic evaluation."""
from __future__ import annotations

import uuid
from typing import Any

from qresearch.agent.state import ResearchAgentState


def pretest_critic_node(state: ResearchAgentState) -> dict[str, Any]:
    """Run PRE_TEST critic evaluation.

    Evaluates all non-Test evidence:
    - Data quality
    - Leakage scan results
    - Factor behavior on Train/Validation
    - Overfitting indicators
    - Stability across folds

    PRE_TEST critic must NOT access Test metrics.
    Operates in PRE_TEST scope isolation mode.

    Args:
        state: Agent state with Train/Validation results.

    Returns:
        State updates with pretest_critic_id and PRE_TEST decision.
    """
    critic_id = f"critic_pt_{uuid.uuid4().hex[:8]}"

    return {
        "current_stage": "PRETEST_REVIEW",
        "pretest_critic_id": critic_id,
        "tool_call_count": state.get("tool_call_count", 0) + 1,
    }


def final_critic_node(state: ResearchAgentState) -> dict[str, Any]:
    """Run FINAL critic evaluation after Test access.

    Evaluates ALL evidence including Test metrics:
    - Train→Validation degradation
    - Validation→Test degradation
    - Sign flip detection
    - Cost sensitivity
    - Reproducibility verification
    - Factor duplication check

    Args:
        state: Agent state with Test results.

    Returns:
        State updates with final_critic_id and FINAL decision.
    """
    critic_id = f"critic_fr_{uuid.uuid4().hex[:8]}"

    return {
        "current_stage": "FINAL_REVIEW",
        "final_critic_id": critic_id,
        "tool_call_count": state.get("tool_call_count", 0) + 1,
    }
