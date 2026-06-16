"""Failure memory — persistent knowledge of past failures to prevent reoccurrence."""
from datetime import UTC, datetime
from typing import Any

from qresearch.experiments.failures import FailureCapturer
from qresearch.experiments.models import FailureRecord, FailureScope
from qresearch.experiments.repository import ExperimentRepository


class FailureMemory:
    """Persistent memory of failures — supports merging, dedup, and test isolation."""

    def __init__(self, repo: ExperimentRepository):
        self.repo = repo
        self.capturer = FailureCapturer(repo)

    def remember(
        self,
        failure_type: str,
        message: str,
        traceback: str = "",
        context: dict[str, Any] | None = None,
        scope: FailureScope = FailureScope.TEST,
        experiment_id: str = "",
        trial_id: str = "",
        factor_hash: str = "",
    ) -> FailureRecord:
        """Record a failure in persistent memory."""
        return self.capturer.capture(
            failure_type=failure_type,
            message=message,
            traceback=traceback,
            context=context,
            scope=scope,
            experiment_id=experiment_id,
            trial_id=trial_id,
            factor_hash=factor_hash,
        )

    def recall(self, fingerprint: str) -> list[FailureRecord]:
        """Recall all failures matching a fingerprint."""
        return self.repo.find_similar_failures(fingerprint)

    def recall_by_scope(self, scope: FailureScope) -> list[FailureRecord]:
        """Recall all failures within a scope."""
        return self.repo.list_failures(scope=scope.value, resolved=False)

    def merge_similar(self, fingerprint: str) -> FailureRecord | None:
        """Merge all failures with the same fingerprint into a single record.

        The earliest failure becomes the primary; others are merged in.
        """
        failures = self.repo.find_similar_failures(fingerprint)
        if len(failures) < 2:
            return failures[0] if failures else None

        # Sort by first_seen_at ascending — earliest is primary
        failures.sort(key=lambda f: f.first_seen_at)
        primary = failures[0]

        for other in failures[1:]:
            primary.merge_in(other)
            other.is_duplicate_of = primary.failure_id
            self.repo.save_failure(other)

        self.repo.save_failure(primary)
        return primary

    def get_test_isolation_issues(self) -> list[FailureRecord]:
        """Get failures that may indicate test isolation problems.

        These are failures that:
        - Appeared in test scope but have similar failures in validation scope
        - Have high occurrence counts (suggesting systemic issue)
        """
        test_failures = self.repo.list_failures(scope="test", resolved=False)
        validation_failures = self.repo.list_failures(scope="validation", resolved=False)
        prod_failures = self.repo.list_failures(scope="production", resolved=False)

        issues: list[FailureRecord] = []
        cross_scope_fps = {f.fingerprint for f in validation_failures + prod_failures}

        # Failures that appear in test AND other scopes → isolation problem
        for f in test_failures:
            if f.fingerprint in cross_scope_fps:
                issues.append(f)

        # High-frequency failures
        for f in test_failures:
            if f.occurrence_count >= 5 and f.failure_id not in {i.failure_id for i in issues}:
                issues.append(f)

        return issues

    def summarize(self, scope: FailureScope = FailureScope.ALL) -> dict[str, Any]:
        """Summarize the failure memory state."""
        scope_val = "" if scope == FailureScope.ALL else scope.value
        all_failures = self.repo.list_failures(scope=scope_val)
        unresolved = [f for f in all_failures if not f.resolved]
        resolved = [f for f in all_failures if f.resolved]

        type_counts: dict[str, int] = {}
        for f in unresolved:
            type_counts[f.failure_type] = type_counts.get(f.failure_type, 0) + 1

        return {
            "total_failures": len(all_failures),
            "unresolved": len(unresolved),
            "resolved": len(resolved),
            "resolution_rate": len(resolved) / max(len(all_failures), 1),
            "top_failure_types": sorted(type_counts.items(), key=lambda x: x[1], reverse=True)[:5],
            "high_frequency_failures": [
                {"type": f.failure_type, "fingerprint": f.fingerprint, "count": f.occurrence_count}
                for f in unresolved if f.occurrence_count >= 3
            ],
        }

    def forget_resolved(self, older_than_days: int = 30) -> int:
        """Remove resolved failures older than the specified days.

        Returns count of removed records.
        """
        resolved = self.repo.list_failures(resolved=True)
        cutoff = datetime.now(UTC).timestamp() - older_than_days * 86400
        removed = 0

        for f in resolved:
            if f.resolved_at:
                try:
                    resolved_ts = datetime.fromisoformat(f.resolved_at).timestamp()
                    if resolved_ts < cutoff:
                        self.repo.conn.execute(
                            "DELETE FROM failures WHERE failure_id = ?", [f.failure_id]
                        )
                        removed += 1
                except (ValueError, TypeError):
                    pass

        return removed
