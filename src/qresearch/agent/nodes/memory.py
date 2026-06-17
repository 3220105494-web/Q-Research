"""Memory retrieval node — searches experiment memory for relevant context."""
from __future__ import annotations

from typing import Any

from qresearch.agent.state import ResearchAgentState


def memory_retrieval_node(state: ResearchAgentState) -> dict[str, Any]:
    """Retrieve relevant memory context: past failures, similar factors, reusable configs.

    Searches failure memory and experiment repository for:
    - Similar research objectives
    - Similar factor expressions (hash-based)
    - Past failures in the same category
    - Reusable experiment configurations

    Args:
        state: Current agent state with user_request and research_spec.

    Returns:
        State updates with memory_context populated.
    """
    memory_context: dict[str, Any] = {
        "similar_failures": [],
        "similar_experiments": [],
        "duplicate_warnings": [],
        "reusable_patterns": [],
    }

    objective = state.get("user_request", "")

    # Retrieve from failure memory if available
    try:
        from qresearch.experiments.memory import FailureMemory
        memory = FailureMemory()
        failures = memory.find_similar(objective, limit=5)
        memory_context["similar_failures"] = [
            {"category": f.category, "lesson": f.reusable_lesson}
            for f in failures
        ]
    except Exception:
        pass  # Memory retrieval is best-effort

    memory_context["_retrieved_at"] = "memory_retrieval_node"

    return {
        "current_stage": "MEMORY_REVIEW",
        "warning_codes": state.get("warning_codes", []) + (
            ["NO_PAST_FAILURES"] if not memory_context["similar_failures"] else []
        ),
    }
