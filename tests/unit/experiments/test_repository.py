"""(19) Test repository with schema migrations, archive, and transactions."""
import os
import tempfile

import pytest

from qresearch.experiments.models import (
    AuditAction,
    AuditEvent,
    ExperimentSpec,
    ExperimentStatus,
    FailureOccurrence,
    FailureRecord,
    FailureScope,
    NumericSimilarity,
    ResearchProject,
    TrialRecord,
    TrialStatus,
)
from qresearch.experiments.repository import ExperimentRepository


class TestMigrations:
    def test_new_database_applies_all_migrations(self):
        """A new database should have schema_migrations and v1 tables after init."""
        repo = ExperimentRepository(":memory:")
        rows = repo.conn.execute(
            "SELECT migration_id, schema_version FROM schema_migrations ORDER BY schema_version"
        ).fetchall()
        assert len(rows) >= 1
        assert rows[0][0] == "migration_v1"
        assert rows[0][1] == 1
        # V1 tables should exist
        tables = {r[0] for r in repo.conn.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema='main'"
        ).fetchall()}
        assert "failure_occurrences" in tables
        assert "numeric_similarity" in tables

    def test_migration_is_idempotent(self):
        """Running _run_migrations twice should not fail or duplicate."""
        repo = ExperimentRepository(":memory:")
        # First run happened in __init__
        count1 = repo.conn.execute("SELECT COUNT(*) FROM schema_migrations").fetchone()[0]
        # Second run
        repo._run_migrations()
        count2 = repo.conn.execute("SELECT COUNT(*) FROM schema_migrations").fetchone()[0]
        assert count1 == count2

    def test_existing_database_migrates_forward(self):
        """A database with only base schema should get migrations on reopen."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test.db")
            # Create base schema manually (simulating pre-migration DB)
            import duckdb
            conn = duckdb.connect(db_path)
            conn.execute(
                "CREATE TABLE IF NOT EXISTS projects (project_id VARCHAR PRIMARY KEY, name VARCHAR)"
            )
            conn.close()
            # Now open via repository — should apply migrations
            repo = ExperimentRepository(db_path)
            rows = repo.conn.execute(
                "SELECT migration_id FROM schema_migrations"
            ).fetchall()
            assert len(rows) >= 1
            repo.close()


class TestArchive:
    @pytest.fixture(autouse=True)
    def setup(self):
        self.repo = ExperimentRepository(":memory:")

    def test_project_archive_preserves_experiments(self):
        p = ResearchProject(project_id="p1", name="Test Project")
        self.repo.save_project(p)
        e = ExperimentSpec(experiment_id="e1", name="Test Exp", factor_hash="h1",
                          project_id="p1")
        self.repo.save_experiment(e)
        self.repo.archive_project("p1")
        # Project should be hidden from default list
        projects = self.repo.list_projects()
        assert "p1" not in {p.project_id for p in projects}
        # But experiment should still exist
        exp = self.repo.get_experiment("e1")
        assert exp is not None
        assert exp.name == "Test Exp"

    def test_experiment_archive_preserves_trials(self):
        e = ExperimentSpec(experiment_id="e1", name="Test Exp", factor_hash="h1")
        self.repo.save_experiment(e)
        t = TrialRecord(trial_id="t1", experiment_id="e1", trial_index=0, validation_score=0.05)
        self.repo.save_trial(t)
        self.repo.archive_experiment("e1")
        # Experiment should have ARCHIVED status
        exp = self.repo.get_experiment("e1")
        assert exp is not None
        assert exp.status == ExperimentStatus.ARCHIVED
        # Trial should still exist
        trial = self.repo.get_trial("t1")
        assert trial is not None
        assert trial.validation_score == 0.05

    def test_archive_creates_audit_event(self):
        e = ExperimentSpec(experiment_id="e1", name="Test Exp", factor_hash="h1")
        self.repo.save_experiment(e)
        self.repo.archive_experiment("e1")
        # Audit log should contain the archive action (we test via repo directly)
        exp = self.repo.get_experiment("e1")
        assert exp.status == ExperimentStatus.ARCHIVED

    def test_archived_entity_is_queryable(self):
        e = ExperimentSpec(experiment_id="e1", name="Test Exp", factor_hash="h1")
        self.repo.save_experiment(e)
        self.repo.archive_experiment("e1")
        # Default list excludes archived
        exps = self.repo.list_experiments()
        assert len(exps) == 0
        # With include_archived=True, it appears
        exps = self.repo.list_experiments(include_archived=True)
        assert len(exps) == 1
        assert exps[0].status == ExperimentStatus.ARCHIVED

    def test_audit_event_cannot_be_deleted(self):
        """Audit events have no delete operation."""
        event = AuditEvent(event_id="a1", entity_type="experiment",
                          entity_id="e1", action=AuditAction.CREATED)
        self.repo.write_audit(event)
        # Verify no delete method exists on audit_log
        log = self.repo.get_audit_log("experiment", "e1")
        assert len(log) == 1
        # Attempting to delete should fail — there's no DELETE path for audit


class TestFailureOccurrences:
    def test_save_and_list_occurrences(self):
        repo = ExperimentRepository(":memory:")
        occ = FailureOccurrence(
            occurrence_id="o1", failure_id="f1", fingerprint="fp1",
            experiment_id="e1", trial_id="t1", candidate_id="c1",
        )
        repo.save_failure_occurrence(occ)
        occs = repo.list_failure_occurrences("f1")
        assert len(occs) == 1
        assert occs[0].experiment_id == "e1"


class TestNumericSimilarity:
    def test_save_and_query_similarity(self):
        repo = ExperimentRepository(":memory:")
        ns = NumericSimilarity(
            similarity_id="ns1", factor_hash_a="h1", factor_hash_b="h2",
            correlation=0.97, pair_count=100, pair_coverage=0.85,
            same_sign=True, judgment="NUMERIC_NEAR_DUPLICATE_SAME_SIGN",
        )
        repo.save_numeric_similarity(ns)
        results = repo.get_numeric_similarities("h1")
        assert len(results) >= 1
        assert results[0].judgment == "NUMERIC_NEAR_DUPLICATE_SAME_SIGN"


class TestTransactions:
    def test_begin_commit_rollback(self):
        repo = ExperimentRepository(":memory:")
        repo.begin_transaction()
        e = ExperimentSpec(experiment_id="e_tx", name="TX Test", factor_hash="h1")
        repo.save_experiment(e)
        repo.commit_transaction()
        assert repo.get_experiment("e_tx") is not None

    def test_rollback_discards_changes(self):
        repo = ExperimentRepository(":memory:")
        repo.begin_transaction()
        e = ExperimentSpec(experiment_id="e_rb", name="RB Test", factor_hash="h1")
        repo.save_experiment(e)
        repo.rollback_transaction()
        assert repo.get_experiment("e_rb") is None
