"""Failure capture and fingerprinting — records failures for future avoidance."""
import uuid
from datetime import UTC, datetime
from typing import Any

from qresearch.experiments.hashing import failure_fingerprint
from qresearch.experiments.models import FailureRecord, FailureScope
from qresearch.experiments.repository import ExperimentRepository


class FailureCapturer:
    """Captures failures with fingerprinting for dedup and memory."""

    def __init__(self, repo: ExperimentRepository):
        self.repo = repo

    def capture(
        self,
        failure_type: str,
        message: str,
        traceback: str = "",
        context: dict[str, Any] | None = None,
        scope: FailureScope = FailureScope.TEST,
        experiment_id: str = "",
        trial_id: str = "",
        factor_hash: str = "",
        tags: list[str] | None = None,
    ) -> FailureRecord:
        """Capture a failure and find or create its record.

        If a failure with the same fingerprint exists, increment its count.
        Otherwise, create a new record.
        """
        fp = failure_fingerprint(
            failure_type, message, traceback.split("\n") if traceback else []
        )

        # Check for existing failure with same fingerprint
        existing = self.repo.find_similar_failures(fp, limit=1)
        now = datetime.now(UTC).isoformat()

        if existing and existing[0].fingerprint == fp:
            # Merge into existing
            record = existing[0]
            record.occurrence_count += 1
            record.last_seen_at = now
            record.context = {**record.context, **(context or {})}
            if not record.resolved:
                record.traceback = traceback or record.traceback
            self.repo.save_failure(record)
            return record

        # Create new record
        record = FailureRecord(
            failure_id=_new_failure_id(),
            fingerprint=fp,
            failure_type=failure_type,
            message=message,
            traceback=traceback,
            context=context or {},
            scope=scope,
            experiment_id=experiment_id,
            trial_id=trial_id,
            factor_hash=factor_hash,
            first_seen_at=now,
            last_seen_at=now,
            tags=tags or [],
        )
        self.repo.save_failure(record)
        return record

    def resolve(self, failure_id: str, resolution_message: str = "") -> FailureRecord | None:
        """Mark a failure as resolved."""
        record = self._get_by_id(failure_id)
        if record is None:
            return None
        record.resolved = True
        record.resolution_message = resolution_message
        record.resolved_at = datetime.now(UTC).isoformat()
        self.repo.save_failure(record)
        return record

    def get_active_failures(self, scope: FailureScope = FailureScope.ALL) -> list[FailureRecord]:
        """Get unresolved failures."""
        resolved = False
        scope_val = "" if scope == FailureScope.ALL else scope.value
        return self.repo.list_failures(scope=scope_val, resolved=resolved)

    def get_failure_rate(self, scope: FailureScope = FailureScope.TEST) -> float:
        """Get failure rate as recent_failures / total_failures."""
        all_failures = self.repo.list_failures(scope=scope.value if scope != FailureScope.ALL else "")
        if not all_failures:
            return 0.0
        unresolved = sum(1 for f in all_failures if not f.resolved)
        return unresolved / len(all_failures)

    def _get_by_id(self, failure_id: str) -> FailureRecord | None:
        """Retrieve a failure by ID (internal helper)."""
        rows = self.repo.conn.execute(
            "SELECT * FROM failures WHERE failure_id = ?", [failure_id]
        ).fetchall()
        if not rows:
            return None
        return self.repo._row_to_failure(rows[0])


def _new_failure_id() -> str:
    return f"fail_{uuid.uuid4().hex[:12]}"
