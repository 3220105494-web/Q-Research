"""Audit append-only enforcement tests."""
import pytest

from qresearch.experiments.repository import ExperimentRepository
from qresearch.experiments.audit import AuditLogger
from qresearch.experiments.models import (
    AuditAction,
    AuditEvent,
    AuditEventConflictError,
    ExperimentSpec,
)


class TestAuditEnforcement:
    def test_audit_repository_has_no_update_operation(self):
        """Audit events are INSERT only — no UPDATE path exists."""
        repo = ExperimentRepository(":memory:")
        audit = AuditLogger(repo)
        event = audit.log("experiment", "e1", AuditAction.CREATED)
        # Write same event_id again — should be INSERT OR REPLACE (idempotent, not update)
        repo.write_audit(event)
        log = audit.get_history("experiment", "e1")
        assert len(log) == 1  # Replaced, not duplicated

    def test_audit_repository_has_no_delete_operation(self):
        """There is no delete_audit method."""
        repo = ExperimentRepository(":memory:")
        # Verify no DELETE method exists on audit log
        assert not hasattr(repo, "delete_audit_event")
        assert not hasattr(repo, "delete_audit")

    def test_duplicate_event_is_idempotent(self):
        repo = ExperimentRepository(":memory:")
        audit = AuditLogger(repo)
        e1 = audit.log("experiment", "e1", AuditAction.CREATED)
        count_before = len(audit.get_history("experiment", "e1"))
        # Re-write same event
        repo.write_audit(e1)
        count_after = len(audit.get_history("experiment", "e1"))
        assert count_before == count_after

    def test_audit_events_are_stably_ordered(self):
        repo = ExperimentRepository(":memory:")
        audit = AuditLogger(repo)
        e1 = audit.log("experiment", "e1", AuditAction.CREATED)
        e2 = audit.log("experiment", "e1", AuditAction.STARTED)
        e3 = audit.log("experiment", "e1", AuditAction.COMPLETED)
        history = audit.get_history("experiment", "e1")
        assert history[0].action == AuditAction.COMPLETED  # Most recent first
        assert len(history) == 3

    def test_archive_does_not_remove_history(self):
        repo = ExperimentRepository(":memory:")
        audit = AuditLogger(repo)
        audit.log("experiment", "e1", AuditAction.CREATED)
        count_before = len(audit.get_history("experiment", "e1"))
        # Archive experiment
        from qresearch.experiments.models import ExperimentSpec
        e = ExperimentSpec(experiment_id="e1", name="Test", factor_hash="h1")
        repo.save_experiment(e)
        repo.archive_experiment("e1")
        count_after = len(audit.get_history("experiment", "e1"))
        assert count_before == count_after  # Archive doesn't delete history


class TestAppendOnlyAudit:
    """Tests for true append-only audit semantics (no INSERT OR REPLACE)."""

    def test_same_event_id_same_payload_is_idempotent(self):
        """Same event_id + same payload should be idempotent, not error."""
        repo = ExperimentRepository(":memory:")
        event = AuditEvent(
            event_id="audit_abc", entity_type="experiment",
            entity_id="e1", action=AuditAction.CREATED,
            payload={"key": "value"},
        )
        r1 = repo.write_audit(event)
        r2 = repo.write_audit(event)  # Same event, same payload
        assert r1.event_id == r2.event_id  # Both return the same event
        # Only one row exists
        log = repo.get_audit_log("experiment", "e1")
        assert len(log) == 1

    def test_same_event_id_different_payload_is_rejected(self):
        """Same event_id + different payload must raise AuditEventConflictError."""
        repo = ExperimentRepository(":memory:")
        e1 = AuditEvent(
            event_id="audit_abc", entity_type="experiment",
            entity_id="e1", action=AuditAction.CREATED,
            payload={"key": "value"},
        )
        repo.write_audit(e1)
        e2 = AuditEvent(
            event_id="audit_abc", entity_type="experiment",
            entity_id="e1", action=AuditAction.UPDATED,
            payload={"key": "different"},
        )
        with pytest.raises(AuditEventConflictError):
            repo.write_audit(e2)

    def test_audit_event_cannot_be_replaced(self):
        """There is no update or replace path for audit events."""
        repo = ExperimentRepository(":memory:")
        repo.write_audit(AuditEvent(
            event_id="audit_xyz", entity_type="experiment",
            entity_id="e1", action=AuditAction.CREATED,
        ))
        # Verify no UPDATE capability
        assert not hasattr(repo, "update_audit")
        log = repo.get_audit_log(entity_id="e1")
        assert len(log) == 1

    def test_audit_history_survives_archive(self):
        """Archiving an entity must not remove its audit history."""
        repo = ExperimentRepository(":memory:")
        repo.save_experiment(ExperimentSpec(experiment_id="e1", name="Test", factor_hash="h1"))
        repo.write_audit(AuditEvent(
            event_id="audit_1", entity_type="experiment",
            entity_id="e1", action=AuditAction.CREATED,
        ))
        repo.write_audit(AuditEvent(
            event_id="audit_2", entity_type="experiment",
            entity_id="e1", action=AuditAction.STARTED,
        ))
        repo.archive_experiment("e1")
        log = repo.get_audit_log(entity_id="e1")
        assert len(log) == 2
