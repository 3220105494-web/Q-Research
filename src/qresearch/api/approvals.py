"""Approval endpoints — list and decide on approval requests."""
from __future__ import annotations

from fastapi import APIRouter

from qresearch.api.errors import NotFoundError
from qresearch.api.schemas import ApprovalDecisionRequest, ApprovalResponse

router = APIRouter(prefix="/agents/{agent_run_id}/approvals", tags=["approvals"])

# Simple in-memory approval store for demo
_approval_store: dict[str, list[dict]] = {}


@router.get("", response_model=list[ApprovalResponse])
async def list_approvals(agent_run_id: str):
    """List pending approval requests for an agent run."""
    approvals = _approval_store.get(agent_run_id, [])
    return [
        ApprovalResponse(
            approval_id=a["approval_id"],
            approval_type=a["type"],
            decision=a.get("decision", "REVISION_REQUESTED"),
            subject_hash=a.get("hash", "unknown"),
        )
        for a in approvals
    ]


@router.post("/{approval_id}", response_model=ApprovalResponse)
async def decide_approval(
    agent_run_id: str,
    approval_id: str,
    body: ApprovalDecisionRequest,
):
    """Submit a human decision on an approval request."""
    approvals = _approval_store.get(agent_run_id, [])
    for a in approvals:
        if a["approval_id"] == approval_id:
            a["decision"] = body.decision
            a["reason"] = body.reason
            return ApprovalResponse(
                approval_id=approval_id,
                approval_type=a["type"],
                decision=body.decision,
                subject_hash=a.get("hash", "unknown"),
            )
    raise NotFoundError("Approval", approval_id)
