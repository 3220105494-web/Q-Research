"""Append-only audit event system — tracks all mutations for reproducibility."""
import uuid
from typing import Any

from qresearch.experiments.models import AuditAction, AuditEvent
from qresearch.experiments.repository import ExperimentRepository


class AuditLogger:
    """Append-only audit logger — all writes are immutable."""

    def __init__(self, repo: ExperimentRepository):
        self.repo = repo

    def log(self, entity_type: str, entity_id: str, action: AuditAction,
            payload: dict[str, Any] | None = None, actor: str = "system", comment: str = "") -> AuditEvent:
        event = AuditEvent(
            event_id=_new_id("audit"),
            entity_type=entity_type,
            entity_id=entity_id,
            action=action,
            actor=actor,
            payload=payload or {},
            comment=comment,
        )
        self.repo.write_audit(event)
        return event

    def get_history(self, entity_type: str, entity_id: str, limit: int = 100) -> list[AuditEvent]:
        return self.repo.get_audit_log(entity_type=entity_type, entity_id=entity_id, limit=limit)

    def get_recent(self, limit: int = 50) -> list[AuditEvent]:
        """Recent audit events across all entities."""
        return self.repo.get_audit_log(limit=limit)


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"
