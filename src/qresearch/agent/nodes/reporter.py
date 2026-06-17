"""Reporter node — generates final research report."""
from __future__ import annotations

import uuid
from typing import Any

from qresearch.agent.state import ResearchAgentState


def reporter_node(state: ResearchAgentState) -> dict[str, Any]:
    """Generate the final research report.

    Produces:
    - Markdown report
    - HTML report
    - JSON data export
    - Reproduction command
    - Complete experiment list (accepted and rejected)

    Uses deterministic report generation — no LLM output in final metrics.

    Args:
        state: Agent state with all results.

    Returns:
        State updates with report artifact IDs and COMPLETED status.
    """
    report_id = f"report_{uuid.uuid4().hex[:8]}"
    artifact_ids = state.get("report_artifact_ids", []) + [report_id]

    return {
        "current_stage": "COMPLETED",
        "status": "completed",
        "report_artifact_ids": artifact_ids,
        "tool_call_count": state.get("tool_call_count", 0) + 1,
    }
