"""Approval handling — plan and test access approval gates."""
import hashlib
import uuid
from typing import Any

from qresearch.agent.models import ApprovalDecision, ApprovalRecord, ApprovalType


class ApprovalGate:
    """Manages human-in-the-loop approval gates."""

    def __init__(self):
        self._records: dict[str, ApprovalRecord] = {}

    def request_approval(
        self,
        agent_run_id: str,
        approval_type: ApprovalType,
        subject_data: dict[str, Any],
        actor: str = "human",
    ) -> ApprovalRecord:
        """Create an approval request. Returns the record — decision must be provided later."""
        subject_hash_val = _hash_dict(subject_data)
        approval_id = f"approval_{uuid.uuid4().hex[:8]}"
        record = ApprovalRecord(
            approval_id=approval_id,
            agent_run_id=agent_run_id,
            approval_type=approval_type.value,  # type: ignore[arg-type]
            subject_hash=subject_hash_val,
            decision=ApprovalDecision.REVISION_REQUESTED.value,  # type: ignore[arg-type]
            actor=actor,
            reason="Awaiting decision",
        )
        self._records[approval_id] = record
        return record

    def decide(
        self,
        approval_id: str,
        decision: ApprovalDecision,
        reason: str = "",
    ) -> ApprovalRecord | None:
        """Record a human decision on an approval request. Immutable — first decision sticks."""
        record = self._records.get(approval_id)
        if record is None:
            return None
        # Immutable: only set if currently in pending state (REVISION_REQUESTED = initial)
        if record.decision == ApprovalDecision.REVISION_REQUESTED.value:
            record.decision = decision.value  # type: ignore[arg-type]
            record.reason = reason
        self._records[approval_id] = record
        return record

    def is_approved(self, approval_id: str) -> bool:
        record = self._records.get(approval_id)
        if record is None:
            return False
        return record.decision == ApprovalDecision.APPROVED.value

    def get_record(self, approval_id: str) -> ApprovalRecord | None:
        return self._records.get(approval_id)


def _hash_dict(data: dict[str, Any]) -> str:
    h = hashlib.sha256()
    for k, v in sorted(data.items()):
        h.update(f"{k}={v}".encode())
    return h.hexdigest()[:16]
