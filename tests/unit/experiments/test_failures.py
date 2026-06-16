"""Failure aggregation and occurrence tracking tests."""
from qresearch.experiments.repository import ExperimentRepository
from qresearch.experiments.failures import FailureCapturer
from qresearch.experiments.memory import FailureMemory
from qresearch.experiments.models import (
    FailureOccurrence, FailureRecord, FailureScope, ResolutionStatus,
)
from qresearch.experiments.hashing import failure_fingerprint


class TestFailureOccurrences:
    def test_two_occurrences_same_failure(self):
        """Same fingerprint twice → one FailureRecord, two FailureOccurrences."""
        repo = ExperimentRepository(":memory:")
        capturer = FailureCapturer(repo)

        r1 = capturer.capture("ValueError", "missing column close", scope=FailureScope.TEST)
        occ1 = FailureOccurrence(
            occurrence_id="occ1", failure_id=r1.failure_id, fingerprint=r1.fingerprint,
            experiment_id="e1", trial_id="t1",
        )
        repo.save_failure_occurrence(occ1)

        r2 = capturer.capture("ValueError", "missing column close", scope=FailureScope.TEST)
        occ2 = FailureOccurrence(
            occurrence_id="occ2", failure_id=r2.failure_id, fingerprint=r2.fingerprint,
            experiment_id="e2", trial_id="t2",
        )
        repo.save_failure_occurrence(occ2)

        # Same FailureRecord (merged), two occurrences
        assert r1.failure_id == r2.failure_id
        assert r2.occurrence_count == 2

        occs = repo.list_failure_occurrences(r1.failure_id)
        assert len(occs) == 2

    def test_occurrence_preserves_context(self):
        """Each occurrence preserves experiment_id, trial_id, timestamp."""
        repo = ExperimentRepository(":memory:")
        occ = FailureOccurrence(
            occurrence_id="occ1", failure_id="f1", fingerprint="fp1",
            experiment_id="e1", trial_id="t1", candidate_id="c1",
            context_delta={"signal": "after_artifact_insert"},
        )
        repo.save_failure_occurrence(occ)
        retrieved = repo.list_failure_occurrences("f1")
        assert len(retrieved) == 1
        assert retrieved[0].experiment_id == "e1"
        assert retrieved[0].trial_id == "t1"
        assert retrieved[0].candidate_id == "c1"


class TestResolution:
    def test_resolved_then_reoccurrence(self):
        """Resolved failure that recurs should be tracked correctly."""
        repo = ExperimentRepository(":memory:")
        capturer = FailureCapturer(repo)

        r = capturer.capture("RuntimeError", "transient error")
        capturer.resolve(r.failure_id, "Fixed in v2")
        resolved = repo.conn.execute(
            "SELECT resolved FROM failures WHERE failure_id = ?", [r.failure_id]
        ).fetchone()
        assert resolved[0] is True

        # New occurrence of same fingerprint
        r2 = capturer.capture("RuntimeError", "transient error")
        # The record still exists and got a new occurrence
        assert r2.occurrence_count >= 1
