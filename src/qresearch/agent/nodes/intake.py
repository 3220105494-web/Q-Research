"""Intake node — parses and validates the research request."""
from __future__ import annotations

from typing import Any

from qresearch.agent.models import ResearchRequest
from qresearch.agent.state import ResearchAgentState


def intake_node(
    state: ResearchAgentState,
    request: ResearchRequest,
) -> dict[str, Any]:
    """Parse the research request and populate initial state.

    Args:
        state: Current agent state.
        request: The user's research request.

    Returns:
        State updates with parsed request and constraints.
    """
    # Validate and normalize the request
    spec = request.model_dump()
    spec["_parsed_objective"] = request.objective.strip()

    # Identify missing or risky fields
    warnings: list[str] = []
    if request.max_candidates > 5:
        warnings.append("HIGH_CANDIDATE_COUNT")
    if request.max_experiments > 10:
        warnings.append("HIGH_EXPERIMENT_BUDGET")

    return {
        "current_stage": "INTAKE",
        "research_spec": spec,
        "user_request": request.objective,
        "warning_codes": state.get("warning_codes", []) + warnings,
    }
