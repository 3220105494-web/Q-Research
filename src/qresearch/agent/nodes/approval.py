"""Approval nodes — human-in-the-loop approval gates."""
from __future__ import annotations

from typing import Any

from qresearch.agent.approvals import ApprovalGate
from qresearch.agent.models import ApprovalDecision, ApprovalType
from qresearch.agent.state import ResearchAgentState


def plan_approval_node(
    state: ResearchAgentState,
    approvals: ApprovalGate,
    decision: ApprovalDecision,
    reason: str = "",
) -> dict[str, Any]:
    """Process a human decision on the research plan.

    Args:
        state: Current agent state with research_plan.
        approvals: Approval gate instance.
        decision: Human decision (APPROVED, REJECTED, or REVISION_REQUESTED).
        reason: Optional reason for the decision.

    Returns:
        State updates reflecting the approval outcome.
    """
    subj = state.get("research_plan") or state.get("research_spec") or {}
    approval = approvals.request_approval(
        state.get("agent_run_id", "unknown"),
        ApprovalType.RESEARCH_PLAN,
        subj,
    )
    approvals.decide(approval.approval_id, decision, reason)

    updates: dict[str, Any] = {
        "approval_requests": state.get("approval_requests", []) + [approval.approval_id],
        "approval_decisions": state.get("approval_decisions", []) + [decision.value],
    }

    if decision == ApprovalDecision.REJECTED:
        updates["current_stage"] = "CANCELLED"
        updates["status"] = "cancelled"
    elif decision == ApprovalDecision.REVISION_REQUESTED:
        updates["current_stage"] = "PLAN_PROPOSED"
        updates["status"] = "revising_plan"
    else:  # APPROVED
        updates["current_stage"] = "GENERATING_CANDIDATES"
        updates["status"] = "running"

    return updates


def test_approval_node(
    state: ResearchAgentState,
    approvals: ApprovalGate,
    decision: ApprovalDecision,
    reason: str = "",
) -> dict[str, Any]:
    """Process a human decision on test access.

    Triple gate enforcement:
    1. Frozen selection exists (selected_candidate_id or candidate_ids)
    2. PRE_TEST critic exists (pretest_critic_id)
    3. Human approval = APPROVED

    Any condition missing → TEST_ACCESS_BLOCKED.

    Args:
        state: Current agent state with pretest_critic_id and candidate info.
        approvals: Approval gate instance.
        decision: Human decision.
        reason: Optional reason.

    Returns:
        State updates with test access or block.
    """
    # Triple gate check
    has_frozen_selection = bool(
        state.get("selected_candidate_id") or state.get("candidate_ids")
    )
    has_pretest = bool(state.get("pretest_critic_id"))

    if not has_frozen_selection or not has_pretest:
        return {
            "current_stage": "BLOCKED",
            "status": "blocked",
            "last_error_code": "TEST_ACCESS_BLOCKED",
        }

    # Record approval
    subj = {
        "pretest_critic_id": state.get("pretest_critic_id"),
        "candidate": state.get("selected_candidate_id"),
    }
    approval = approvals.request_approval(
        state.get("agent_run_id", "unknown"),
        ApprovalType.TEST_ACCESS,
        subj,
    )
    approvals.decide(approval.approval_id, decision, reason)

    updates: dict[str, Any] = {
        "approval_requests": state.get("approval_requests", []) + [approval.approval_id],
        "approval_decisions": state.get("approval_decisions", []) + [decision.value],
    }

    if decision == ApprovalDecision.APPROVED:
        updates["current_stage"] = "TESTING"
    else:
        updates["current_stage"] = "BLOCKED"
        updates["status"] = "blocked"
        updates["last_error_code"] = "TEST_ACCESS_BLOCKED"

    return updates
