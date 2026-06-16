"""DuckDB-based experiment repository — persists experiments, trials, lineage, failures."""
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import duckdb

from qresearch.experiments.models import (
    AuditAction,
    AuditEvent,
    AuditEventConflictError,
    ExperimentSpec,
    ExperimentStatus,
    FailureOccurrence,
    FailureRecord,
    FailureScope,
    LineageEdge,
    NumericSimilarity,
    ReproductionManifest,
    ResearchProject,
    TrialRecord,
    TrialStatus,
)

CURRENT_SCHEMA_VERSION = 1

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS projects (
    project_id VARCHAR PRIMARY KEY,
    name VARCHAR NOT NULL,
    description VARCHAR DEFAULT '',
    experiments_json VARCHAR DEFAULT '[]',
    metadata_json VARCHAR DEFAULT '{}',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS experiments (
    experiment_id VARCHAR PRIMARY KEY,
    project_id VARCHAR DEFAULT '',
    name VARCHAR NOT NULL,
    description VARCHAR DEFAULT '',
    status VARCHAR DEFAULT 'planned',
    data_config_hash VARCHAR DEFAULT '',
    factor_config_hash VARCHAR DEFAULT '',
    evaluation_config_hash VARCHAR DEFAULT '',
    portfolio_config_hash VARCHAR DEFAULT '',
    backtest_config_hash VARCHAR DEFAULT '',
    validation_config_hash VARCHAR DEFAULT '',
    factor_expression VARCHAR DEFAULT '',
    factor_hash VARCHAR DEFAULT '',
    max_trials INTEGER DEFAULT 10,
    min_valid_dates INTEGER DEFAULT 30,
    tags_json VARCHAR DEFAULT '[]',
    research_notes VARCHAR DEFAULT '',
    parent_experiment_id VARCHAR,
    created_at VARCHAR DEFAULT '',
    started_at VARCHAR,
    completed_at VARCHAR,
    duration_seconds DOUBLE,
    best_trial_id VARCHAR,
    best_score DOUBLE,
    summary_metrics_json VARCHAR DEFAULT '{}',
    trial_count INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS trials (
    trial_id VARCHAR PRIMARY KEY,
    experiment_id VARCHAR NOT NULL,
    trial_index INTEGER NOT NULL,
    status VARCHAR DEFAULT 'pending',
    input_hash VARCHAR DEFAULT '',
    config_snapshot_json VARCHAR DEFAULT '{}',
    candidate_id VARCHAR DEFAULT '',
    train_score DOUBLE,
    validation_score DOUBLE,
    test_score DOUBLE,
    scores_json VARCHAR DEFAULT '{}',
    artifacts_json VARCHAR DEFAULT '[]',
    created_at VARCHAR DEFAULT '',
    started_at VARCHAR,
    completed_at VARCHAR,
    duration_seconds DOUBLE,
    cached_from_trial_id VARCHAR,
    cache_hit BOOLEAN DEFAULT FALSE,
    error_message VARCHAR,
    error_traceback VARCHAR
);

CREATE TABLE IF NOT EXISTS artifacts (
    artifact_id VARCHAR PRIMARY KEY,
    experiment_id VARCHAR NOT NULL,
    trial_id VARCHAR DEFAULT '',
    artifact_type VARCHAR DEFAULT 'other',
    artifact_path VARCHAR NOT NULL,
    artifact_hash VARCHAR DEFAULT '',
    byte_size BIGINT DEFAULT 0,
    metadata_json VARCHAR DEFAULT '{}',
    created_at VARCHAR DEFAULT ''
);

CREATE TABLE IF NOT EXISTS lineage_edges (
    edge_id VARCHAR PRIMARY KEY,
    parent_factor_hash VARCHAR NOT NULL,
    child_factor_hash VARCHAR NOT NULL,
    operation VARCHAR DEFAULT '',
    parameters_json VARCHAR DEFAULT '{}',
    experiment_id VARCHAR DEFAULT '',
    created_at VARCHAR DEFAULT '',
    metadata_json VARCHAR DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS failures (
    failure_id VARCHAR PRIMARY KEY,
    fingerprint VARCHAR NOT NULL,
    failure_type VARCHAR NOT NULL,
    message VARCHAR NOT NULL,
    traceback VARCHAR DEFAULT '',
    context_json VARCHAR DEFAULT '{}',
    scope VARCHAR DEFAULT 'test',
    experiment_id VARCHAR DEFAULT '',
    trial_id VARCHAR DEFAULT '',
    factor_hash VARCHAR DEFAULT '',
    resolved BOOLEAN DEFAULT FALSE,
    resolution_message VARCHAR DEFAULT '',
    resolved_at VARCHAR,
    occurrence_count INTEGER DEFAULT 1,
    first_seen_at VARCHAR DEFAULT '',
    last_seen_at VARCHAR DEFAULT '',
    merged_from_json VARCHAR DEFAULT '[]',
    is_duplicate_of VARCHAR,
    total_occurrences_across_duplicates INTEGER DEFAULT 0,
    visible_to_json VARCHAR DEFAULT '[]',
    tags_json VARCHAR DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS audit_log (
    event_id VARCHAR PRIMARY KEY,
    entity_type VARCHAR NOT NULL,
    entity_id VARCHAR NOT NULL,
    action VARCHAR NOT NULL,
    timestamp VARCHAR DEFAULT '',
    actor VARCHAR DEFAULT 'system',
    payload_json VARCHAR DEFAULT '{}',
    comment VARCHAR DEFAULT ''
);

CREATE TABLE IF NOT EXISTS reproduction_manifests (
    manifest_id VARCHAR PRIMARY KEY,
    experiment_id VARCHAR NOT NULL,
    config_snapshot_json VARCHAR DEFAULT '{}',
    factor_expression VARCHAR DEFAULT '',
    data_source VARCHAR DEFAULT '',
    required_artifacts_json VARCHAR DEFAULT '[]',
    step_sequence_json VARCHAR DEFAULT '[]',
    expected_outputs_json VARCHAR DEFAULT '{}',
    created_at VARCHAR DEFAULT '',
    verified BOOLEAN DEFAULT FALSE,
    verified_at VARCHAR,
    verification_result VARCHAR DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_trials_experiment ON trials(experiment_id);
CREATE INDEX IF NOT EXISTS idx_trials_input_hash ON trials(input_hash);
CREATE INDEX IF NOT EXISTS idx_lineage_parent ON lineage_edges(parent_factor_hash);
CREATE INDEX IF NOT EXISTS idx_lineage_child ON lineage_edges(child_factor_hash);
CREATE INDEX IF NOT EXISTS idx_failures_fingerprint ON failures(fingerprint);
CREATE INDEX IF NOT EXISTS idx_failures_type ON failures(failure_type);
CREATE INDEX IF NOT EXISTS idx_audit_entity ON audit_log(entity_type, entity_id);
CREATE INDEX IF NOT EXISTS idx_experiments_project ON experiments(project_id);
CREATE INDEX IF NOT EXISTS idx_experiments_hash ON experiments(factor_hash);
"""

MIGRATION_V1_SQL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    migration_id VARCHAR PRIMARY KEY,
    schema_version INTEGER NOT NULL,
    applied_at VARCHAR DEFAULT '',
    migration_checksum VARCHAR DEFAULT '',
    description VARCHAR DEFAULT ''
);

CREATE TABLE IF NOT EXISTS failure_occurrences (
    occurrence_id VARCHAR PRIMARY KEY,
    failure_id VARCHAR NOT NULL,
    fingerprint VARCHAR NOT NULL,
    experiment_id VARCHAR DEFAULT '',
    trial_id VARCHAR DEFAULT '',
    candidate_id VARCHAR DEFAULT '',
    timestamp VARCHAR DEFAULT '',
    context_delta_json VARCHAR DEFAULT '{}',
    traceback_snippet VARCHAR DEFAULT ''
);

CREATE TABLE IF NOT EXISTS numeric_similarity (
    similarity_id VARCHAR PRIMARY KEY,
    factor_hash_a VARCHAR NOT NULL,
    factor_hash_b VARCHAR NOT NULL,
    correlation DOUBLE DEFAULT 0.0,
    method VARCHAR DEFAULT 'pearson',
    pair_count INTEGER DEFAULT 0,
    pair_coverage DOUBLE DEFAULT 0.0,
    same_sign BOOLEAN DEFAULT TRUE,
    judgment VARCHAR DEFAULT '',
    experiment_id VARCHAR DEFAULT '',
    created_at VARCHAR DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_failure_occurrences_failure ON failure_occurrences(failure_id);
CREATE INDEX IF NOT EXISTS idx_failure_occurrences_fingerprint ON failure_occurrences(fingerprint);
CREATE INDEX IF NOT EXISTS idx_numeric_similarity_a ON numeric_similarity(factor_hash_a);
CREATE INDEX IF NOT EXISTS idx_numeric_similarity_b ON numeric_similarity(factor_hash_b);
"""


class ExperimentRepository:
    """DuckDB-backed repository for the experiments domain."""

    def __init__(self, db_path: str = ":memory:"):
        self.db_path = db_path
        self._conn: duckdb.DuckDBPyConnection | None = None

    @property
    def conn(self) -> duckdb.DuckDBPyConnection:
        if self._conn is None:
            self._conn = duckdb.connect(self.db_path)
            self._init_schema()
        return self._conn

    def _init_schema(self) -> None:
        assert self._conn is not None
        for stmt in SCHEMA_SQL.split(";"):
            stmt = stmt.strip()
            if stmt:
                self._conn.execute(stmt)
        self._run_migrations()

    def _run_migrations(self) -> None:
        """Apply pending migrations. Idempotent — tracks applied migrations."""
        assert self._conn is not None
        # Ensure schema_migrations table exists (it may not on first run)
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS schema_migrations (
                migration_id VARCHAR PRIMARY KEY,
                schema_version INTEGER NOT NULL,
                applied_at VARCHAR DEFAULT '',
                migration_checksum VARCHAR DEFAULT '',
                description VARCHAR DEFAULT ''
            )"""
        )
        applied = {r[0] for r in self._conn.execute(
            "SELECT migration_id FROM schema_migrations"
        ).fetchall()}

        checksum = hashlib.sha256(MIGRATION_V1_SQL.encode()).hexdigest()[:16]

        if "migration_v1" not in applied:
            # Apply v1 migration
            for stmt in MIGRATION_V1_SQL.split(";"):
                stmt = stmt.strip()
                if stmt:
                    self._conn.execute(stmt)
            from datetime import UTC, datetime
            self._conn.execute(
                """INSERT INTO schema_migrations
                   (migration_id, schema_version, applied_at, migration_checksum, description)
                   VALUES (?, ?, ?, ?, ?)""",
                ["migration_v1", 1, datetime.now(UTC).isoformat(), checksum,
                 "Add failure_occurrences, numeric_similarity, schema_migrations tables"],
            )

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def ensure_file_db(self) -> "ExperimentRepository":
        """Switch from :memory: to a persistent file if needed."""
        if self.db_path == ":memory:":
            return self
        directory = os.path.dirname(self.db_path)
        if directory:
            Path(directory).mkdir(parents=True, exist_ok=True)
        return self

    # ── Transactions ──

    def begin_transaction(self) -> None:
        self.conn.execute("BEGIN TRANSACTION")

    def commit_transaction(self) -> None:
        self.conn.execute("COMMIT")

    def rollback_transaction(self) -> None:
        self.conn.execute("ROLLBACK")

    # ── Projects ──

    def save_project(self, project: ResearchProject) -> None:
        self.conn.execute(
            """INSERT OR REPLACE INTO projects
               (project_id, name, description, experiments_json, metadata_json, updated_at)
               VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP)""",
            [project.project_id, project.name, project.description,
             json.dumps(project.experiments), json.dumps(project.metadata)],
        )

    def get_project(self, project_id: str) -> ResearchProject | None:
        row = self.conn.execute(
            "SELECT project_id, name, description, experiments_json, metadata_json FROM projects WHERE project_id = ?",
            [project_id],
        ).fetchone()
        if row is None:
            return None
        return ResearchProject(
            project_id=row[0], name=row[1], description=row[2],
            experiments=json.loads(row[3]), metadata=json.loads(row[4]),
        )

    def archive_project(self, project_id: str) -> None:
        """Archive a project (soft-delete). Preserves all child experiments."""
        self.conn.execute(
            "UPDATE projects SET metadata_json = ? WHERE project_id = ?",
            [json.dumps({"archived": True}), project_id],
        )

    def list_projects(self, include_archived: bool = False) -> list[ResearchProject]:
        rows = self.conn.execute(
            "SELECT project_id, name, description, experiments_json, metadata_json FROM projects ORDER BY name"
        ).fetchall()
        results = [ResearchProject(project_id=r[0], name=r[1], description=r[2],
                                experiments=json.loads(r[3]), metadata=json.loads(r[4]))
                for r in rows]
        if not include_archived:
            results = [p for p in results if not p.metadata.get("archived", False)]
        return results

    # ── Archive ──

    def archive_experiment(self, experiment_id: str) -> None:
        """Archive an experiment (soft-delete). Preserves all trials and artifacts."""
        self.conn.execute(
            "UPDATE experiments SET status = ? WHERE experiment_id = ?",
            [ExperimentStatus.ARCHIVED.value, experiment_id],
        )

    def save_experiment(self, exp: ExperimentSpec) -> None:
        self.conn.execute(
            """INSERT OR REPLACE INTO experiments
               (experiment_id, project_id, name, description, status,
                data_config_hash, factor_config_hash, evaluation_config_hash,
                portfolio_config_hash, backtest_config_hash, validation_config_hash,
                factor_expression, factor_hash, max_trials, min_valid_dates,
                tags_json, research_notes, parent_experiment_id,
                created_at, started_at, completed_at, duration_seconds,
                best_trial_id, best_score, summary_metrics_json, trial_count)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            [exp.experiment_id, exp.project_id, exp.name, exp.description, exp.status.value,
             exp.data_config_hash, exp.factor_config_hash, exp.evaluation_config_hash,
             exp.portfolio_config_hash, exp.backtest_config_hash, exp.validation_config_hash,
             exp.factor_expression, exp.factor_hash, exp.max_trials, exp.min_valid_dates,
             json.dumps(exp.tags), exp.research_notes, exp.parent_experiment_id,
             exp.created_at, exp.started_at, exp.completed_at, exp.duration_seconds,
             exp.best_trial_id, exp.best_score, json.dumps(exp.summary_metrics), exp.trial_count],
        )

    def get_experiment(self, experiment_id: str) -> ExperimentSpec | None:
        row = self.conn.execute(
            "SELECT * FROM experiments WHERE experiment_id = ?", [experiment_id]
        ).fetchone()
        if row is None:
            return None
        return self._row_to_experiment(row)

    def list_experiments(self, project_id: str = "", status: str = "",
                         include_archived: bool = False) -> list[ExperimentSpec]:
        query = "SELECT * FROM experiments WHERE 1=1"
        params: list[Any] = []
        if project_id:
            query += " AND project_id = ?"
            params.append(project_id)
        if status:
            query += " AND status = ?"
            params.append(status)
        if not include_archived:
            query += " AND status != ?"
            params.append(ExperimentStatus.ARCHIVED.value)
        query += " ORDER BY created_at DESC"
        rows = self.conn.execute(query, params).fetchall()
        return [self._row_to_experiment(r) for r in rows]

    def find_by_factor_hash(self, factor_hash: str) -> list[ExperimentSpec]:
        rows = self.conn.execute(
            "SELECT * FROM experiments WHERE factor_hash = ?", [factor_hash]
        ).fetchall()
        return [self._row_to_experiment(r) for r in rows]

    def _row_to_experiment(self, row: tuple) -> ExperimentSpec:  # type: ignore[type-arg]  # DuckDB row is untyped
        cols = [
            "experiment_id", "project_id", "name", "description", "status",
            "data_config_hash", "factor_config_hash", "evaluation_config_hash",
            "portfolio_config_hash", "backtest_config_hash", "validation_config_hash",
            "factor_expression", "factor_hash", "max_trials", "min_valid_dates",
            "tags_json", "research_notes", "parent_experiment_id",
            "created_at", "started_at", "completed_at", "duration_seconds",
            "best_trial_id", "best_score", "summary_metrics_json", "trial_count",
        ]
        d = dict(zip(cols, row))
        return ExperimentSpec(
            experiment_id=d["experiment_id"], project_id=d["project_id"] or "",
            name=d["name"], description=d["description"] or "",
            status=ExperimentStatus(d["status"]),
            data_config_hash=d["data_config_hash"] or "",
            factor_config_hash=d["factor_config_hash"] or "",
            evaluation_config_hash=d["evaluation_config_hash"] or "",
            portfolio_config_hash=d["portfolio_config_hash"] or "",
            backtest_config_hash=d["backtest_config_hash"] or "",
            validation_config_hash=d["validation_config_hash"] or "",
            factor_expression=d["factor_expression"] or "",
            factor_hash=d["factor_hash"] or "",
            max_trials=d["max_trials"], min_valid_dates=d["min_valid_dates"],
            tags=json.loads(d["tags_json"]) if d["tags_json"] else [],
            research_notes=d["research_notes"] or "",
            parent_experiment_id=d["parent_experiment_id"],
            created_at=d["created_at"] or "",
            started_at=d["started_at"], completed_at=d["completed_at"],
            duration_seconds=d["duration_seconds"],
            best_trial_id=d["best_trial_id"], best_score=d["best_score"],
            summary_metrics=json.loads(d["summary_metrics_json"]) if d["summary_metrics_json"] else {},
            trial_count=d["trial_count"] or 0,
        )

    # ── Trials ──

    def save_trial(self, trial: TrialRecord) -> None:
        self.conn.execute(
            """INSERT OR REPLACE INTO trials
               (trial_id, experiment_id, trial_index, status, input_hash,
                config_snapshot_json, candidate_id, train_score, validation_score,
                test_score, scores_json, artifacts_json, created_at, started_at,
                completed_at, duration_seconds, cached_from_trial_id, cache_hit,
                error_message, error_traceback)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            [trial.trial_id, trial.experiment_id, trial.trial_index, trial.status.value,
             trial.input_hash, json.dumps(trial.config_snapshot), trial.candidate_id,
             trial.train_score, trial.validation_score, trial.test_score,
             json.dumps(trial.scores), json.dumps(trial.artifacts),
             trial.created_at, trial.started_at, trial.completed_at,
             trial.duration_seconds, trial.cached_from_trial_id, trial.cache_hit,
             trial.error_message, trial.error_traceback],
        )

    def get_trial(self, trial_id: str) -> TrialRecord | None:
        row = self.conn.execute(
            "SELECT * FROM trials WHERE trial_id = ?", [trial_id]
        ).fetchone()
        if row is None:
            return None
        return self._row_to_trial(row)

    def list_trials(self, experiment_id: str) -> list[TrialRecord]:
        rows = self.conn.execute(
            "SELECT * FROM trials WHERE experiment_id = ? ORDER BY trial_index",
            [experiment_id],
        ).fetchall()
        return [self._row_to_trial(r) for r in rows]

    def find_trial_by_input_hash(self, input_hash: str) -> TrialRecord | None:
        row = self.conn.execute(
            "SELECT * FROM trials WHERE input_hash = ? AND cache_hit = FALSE LIMIT 1",
            [input_hash],
        ).fetchone()
        if row is None:
            return None
        return self._row_to_trial(row)

    def _row_to_trial(self, row: tuple) -> TrialRecord:  # type: ignore[type-arg]  # DuckDB row is untyped
        cols = [
            "trial_id", "experiment_id", "trial_index", "status", "input_hash",
            "config_snapshot_json", "candidate_id", "train_score", "validation_score",
            "test_score", "scores_json", "artifacts_json", "created_at", "started_at",
            "completed_at", "duration_seconds", "cached_from_trial_id", "cache_hit",
            "error_message", "error_traceback",
        ]
        d = dict(zip(cols, row))
        return TrialRecord(
            trial_id=d["trial_id"], experiment_id=d["experiment_id"],
            trial_index=d["trial_index"], status=TrialStatus(d["status"]),
            input_hash=d["input_hash"] or "",
            config_snapshot=json.loads(d["config_snapshot_json"]) if d["config_snapshot_json"] else {},
            candidate_id=d["candidate_id"] or "",
            train_score=d["train_score"], validation_score=d["validation_score"],
            test_score=d["test_score"],
            scores=json.loads(d["scores_json"]) if d["scores_json"] else {},
            artifacts=json.loads(d["artifacts_json"]) if d["artifacts_json"] else [],
            created_at=d["created_at"] or "", started_at=d["started_at"],
            completed_at=d["completed_at"], duration_seconds=d["duration_seconds"],
            cached_from_trial_id=d["cached_from_trial_id"], cache_hit=d["cache_hit"] or False,
            error_message=d["error_message"], error_traceback=d["error_traceback"],
        )

    # ── Lineage ──

    def save_lineage_edge(self, edge: LineageEdge) -> None:
        self.conn.execute(
            """INSERT OR REPLACE INTO lineage_edges
               (edge_id, parent_factor_hash, child_factor_hash, operation,
                parameters_json, experiment_id, created_at, metadata_json)
               VALUES (?,?,?,?,?,?,?,?)""",
            [edge.edge_id, edge.parent_factor_hash, edge.child_factor_hash,
             edge.operation, json.dumps(edge.parameters), edge.experiment_id,
             edge.created_at, json.dumps(edge.metadata)],
        )

    def get_children(self, factor_hash: str) -> list[LineageEdge]:
        rows = self.conn.execute(
            "SELECT * FROM lineage_edges WHERE parent_factor_hash = ?", [factor_hash]
        ).fetchall()
        return [self._row_to_lineage(r) for r in rows]

    def get_parents(self, factor_hash: str) -> list[LineageEdge]:
        rows = self.conn.execute(
            "SELECT * FROM lineage_edges WHERE child_factor_hash = ?", [factor_hash]
        ).fetchall()
        return [self._row_to_lineage(r) for r in rows]

    def get_all_edges(self) -> list[LineageEdge]:
        rows = self.conn.execute("SELECT * FROM lineage_edges").fetchall()
        return [self._row_to_lineage(r) for r in rows]

    def _row_to_lineage(self, row: tuple) -> LineageEdge:  # type: ignore[type-arg]  # DuckDB row is untyped
        cols = [
            "edge_id", "parent_factor_hash", "child_factor_hash", "operation",
            "parameters_json", "experiment_id", "created_at", "metadata_json",
        ]
        d = dict(zip(cols, row))
        return LineageEdge(
            edge_id=d["edge_id"], parent_factor_hash=d["parent_factor_hash"],
            child_factor_hash=d["child_factor_hash"], operation=d["operation"] or "",
            parameters=json.loads(d["parameters_json"]) if d["parameters_json"] else {},
            experiment_id=d["experiment_id"] or "", created_at=d["created_at"] or "",
            metadata=json.loads(d["metadata_json"]) if d["metadata_json"] else {},
        )

    # ── Failures ──

    def save_failure(self, failure: FailureRecord) -> None:
        self.conn.execute(
            """INSERT OR REPLACE INTO failures
               (failure_id, fingerprint, failure_type, message, traceback,
                context_json, scope, experiment_id, trial_id, factor_hash,
                resolved, resolution_message, resolved_at, occurrence_count,
                first_seen_at, last_seen_at, merged_from_json, is_duplicate_of,
                total_occurrences_across_duplicates, visible_to_json, tags_json)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            [failure.failure_id, failure.fingerprint, failure.failure_type,
             failure.message, failure.traceback, json.dumps(failure.context),
             failure.scope.value, failure.experiment_id, failure.trial_id,
             failure.factor_hash, failure.resolved, failure.resolution_message,
             failure.resolved_at, failure.occurrence_count,
             failure.first_seen_at, failure.last_seen_at,
             json.dumps(failure.merged_from), failure.is_duplicate_of,
             failure.total_occurrences_across_duplicates,
             json.dumps(failure.visible_to), json.dumps(failure.tags)],
        )

    def find_failures_by_fingerprint(self, fingerprint: str) -> list[FailureRecord]:
        rows = self.conn.execute(
            "SELECT * FROM failures WHERE fingerprint = ?", [fingerprint]
        ).fetchall()
        return [self._row_to_failure(r) for r in rows]

    def list_failures(self, scope: str = "", resolved: bool | None = None) -> list[FailureRecord]:
        query = "SELECT * FROM failures WHERE 1=1"
        params: list = []  # type: ignore[type-arg]
        if scope:
            query += " AND scope = ?"
            params.append(scope)
        if resolved is not None:
            query += " AND resolved = ?"
            params.append(resolved)
        query += " ORDER BY last_seen_at DESC"
        rows = self.conn.execute(query, params).fetchall()
        return [self._row_to_failure(r) for r in rows]

    def find_similar_failures(self, fingerprint: str, limit: int = 10) -> list[FailureRecord]:
        rows = self.conn.execute(
            "SELECT * FROM failures WHERE fingerprint = ? ORDER BY last_seen_at DESC LIMIT ?",
            [fingerprint, limit],
        ).fetchall()
        return [self._row_to_failure(r) for r in rows]

    def _row_to_failure(self, row: tuple) -> FailureRecord:  # type: ignore[type-arg]  # DuckDB row is untyped
        cols = [
            "failure_id", "fingerprint", "failure_type", "message", "traceback",
            "context_json", "scope", "experiment_id", "trial_id", "factor_hash",
            "resolved", "resolution_message", "resolved_at", "occurrence_count",
            "first_seen_at", "last_seen_at", "merged_from_json", "is_duplicate_of",
            "total_occurrences_across_duplicates", "visible_to_json", "tags_json",
        ]
        d = dict(zip(cols, row))
        return FailureRecord(
            failure_id=d["failure_id"], fingerprint=d["fingerprint"],
            failure_type=d["failure_type"], message=d["message"],
            traceback=d["traceback"] or "",
            context=json.loads(d["context_json"]) if d["context_json"] else {},
            scope=FailureScope(d["scope"]),
            experiment_id=d["experiment_id"] or "", trial_id=d["trial_id"] or "",
            factor_hash=d["factor_hash"] or "",
            resolved=d["resolved"] or False,
            resolution_message=d["resolution_message"] or "",
            resolved_at=d["resolved_at"],
            occurrence_count=d["occurrence_count"] or 1,
            first_seen_at=d["first_seen_at"] or "",
            last_seen_at=d["last_seen_at"] or "",
            merged_from=json.loads(d["merged_from_json"]) if d["merged_from_json"] else [],
            is_duplicate_of=d["is_duplicate_of"],
            total_occurrences_across_duplicates=d["total_occurrences_across_duplicates"] or 0,
            visible_to=json.loads(d["visible_to_json"]) if d["visible_to_json"] else [],
            tags=json.loads(d["tags_json"]) if d["tags_json"] else [],
        )

    # ── Audit Log ──

    def write_audit(self, event: AuditEvent) -> AuditEvent:
        """Append-only audit write. Idempotent for same event_id + same payload.
        Raises AuditEventConflictError for same event_id + different payload.
        """
        new_payload = json.dumps(event.payload)
        existing = self.conn.execute(
            "SELECT payload_json, action, timestamp FROM audit_log WHERE event_id = ?",
            [event.event_id],
        ).fetchone()
        if existing is not None:
            existing_payload = existing[0]
            if existing_payload == new_payload:
                # Idempotent: same event, same payload → return existing record
                row = self.conn.execute(
                    "SELECT * FROM audit_log WHERE event_id = ?", [event.event_id]
                ).fetchone()
                return self._row_to_audit(row)  # type: ignore[arg-type]
            raise AuditEventConflictError(
                f"Audit event {event.event_id} already exists with different payload. "
                f"Existing action: {existing[1]}, new action: {event.action.value}"
            )
        self.conn.execute(
            """INSERT INTO audit_log
               (event_id, entity_type, entity_id, action, timestamp, actor, payload_json, comment)
               VALUES (?,?,?,?,?,?,?,?)""",
            [event.event_id, event.entity_type, event.entity_id, event.action.value,
             event.timestamp, event.actor, new_payload, event.comment],
        )
        return event

    def get_audit_log(self, entity_type: str = "", entity_id: str = "", limit: int = 100) -> list[AuditEvent]:
        query = "SELECT * FROM audit_log WHERE 1=1"
        params: list[Any] = []
        if entity_type:
            query += " AND entity_type = ?"
            params.append(entity_type)
        if entity_id:
            query += " AND entity_id = ?"
            params.append(entity_id)
        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)
        rows = self.conn.execute(query, params).fetchall()
        return [self._row_to_audit(r) for r in rows]

    def _row_to_audit(self, row: tuple) -> AuditEvent:  # type: ignore[type-arg]  # DuckDB row is untyped
        cols = ["event_id", "entity_type", "entity_id", "action", "timestamp",
                "actor", "payload_json", "comment"]
        d = dict(zip(cols, row))
        return AuditEvent(
            event_id=d["event_id"], entity_type=d["entity_type"],
            entity_id=d["entity_id"], action=AuditAction(d["action"]),
            timestamp=d["timestamp"] or "", actor=d["actor"] or "system",
            payload=json.loads(d["payload_json"]) if d["payload_json"] else {},
            comment=d["comment"] or "",
        )

    # ── Reproduction Manifests ──

    def save_manifest(self, manifest: ReproductionManifest) -> None:
        self.conn.execute(
            """INSERT OR REPLACE INTO reproduction_manifests
               (manifest_id, experiment_id, config_snapshot_json, factor_expression,
                data_source, required_artifacts_json, step_sequence_json,
                expected_outputs_json, created_at, verified, verified_at, verification_result)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            [manifest.manifest_id, manifest.experiment_id,
             json.dumps(manifest.config_snapshot), manifest.factor_expression,
             manifest.data_source, json.dumps(manifest.required_artifacts),
             json.dumps(manifest.step_sequence), json.dumps(manifest.expected_outputs),
             manifest.created_at, manifest.verified, manifest.verified_at,
             manifest.verification_result],
        )

    def get_manifest(self, experiment_id: str) -> ReproductionManifest | None:
        row = self.conn.execute(
            "SELECT * FROM reproduction_manifests WHERE experiment_id = ?", [experiment_id]
        ).fetchone()
        if row is None:
            return None
        return self._row_to_manifest(row)

    def _row_to_manifest(self, row: tuple) -> ReproductionManifest:  # type: ignore[type-arg]  # DuckDB row is untyped
        cols = [
            "manifest_id", "experiment_id", "config_snapshot_json", "factor_expression",
            "data_source", "required_artifacts_json", "step_sequence_json",
            "expected_outputs_json", "created_at", "verified", "verified_at", "verification_result",
        ]
        d = dict(zip(cols, row))
        return ReproductionManifest(
            manifest_id=d["manifest_id"], experiment_id=d["experiment_id"],
            config_snapshot=json.loads(d["config_snapshot_json"]) if d["config_snapshot_json"] else {},
            factor_expression=d["factor_expression"] or "",
            data_source=d["data_source"] or "",
            required_artifacts=json.loads(d["required_artifacts_json"]) if d["required_artifacts_json"] else [],
            step_sequence=json.loads(d["step_sequence_json"]) if d["step_sequence_json"] else [],
            expected_outputs=json.loads(d["expected_outputs_json"]) if d["expected_outputs_json"] else {},
            created_at=d["created_at"] or "",
            verified=d["verified"] or False, verified_at=d["verified_at"],
            verification_result=d["verification_result"] or "",
        )

    # ── Failure Occurrences ──

    def save_failure_occurrence(self, occ: FailureOccurrence) -> None:
        self.conn.execute(
            """INSERT OR REPLACE INTO failure_occurrences
               (occurrence_id, failure_id, fingerprint, experiment_id, trial_id,
                candidate_id, timestamp, context_delta_json, traceback_snippet)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            [occ.occurrence_id, occ.failure_id, occ.fingerprint, occ.experiment_id,
             occ.trial_id, occ.candidate_id, occ.timestamp,
             json.dumps(occ.context_delta), occ.traceback_snippet],
        )

    def list_failure_occurrences(self, failure_id: str) -> list[FailureOccurrence]:
        rows = self.conn.execute(
            "SELECT * FROM failure_occurrences WHERE failure_id = ? ORDER BY timestamp",
            [failure_id],
        ).fetchall()
        return [self._row_to_occurrence(r) for r in rows]

    def _row_to_occurrence(self, row: tuple) -> FailureOccurrence:  # type: ignore[type-arg]  # DuckDB row is untyped
        cols = ["occurrence_id", "failure_id", "fingerprint", "experiment_id",
                "trial_id", "candidate_id", "timestamp", "context_delta_json",
                "traceback_snippet"]
        d = dict(zip(cols, row))
        return FailureOccurrence(
            occurrence_id=d["occurrence_id"], failure_id=d["failure_id"],
            fingerprint=d["fingerprint"] or "",
            experiment_id=d["experiment_id"] or "",
            trial_id=d["trial_id"] or "", candidate_id=d["candidate_id"] or "",
            timestamp=d["timestamp"] or "",
            context_delta=json.loads(d["context_delta_json"]) if d["context_delta_json"] else {},
            traceback_snippet=d["traceback_snippet"] or "",
        )

    # ── Numeric Similarity ──

    def save_numeric_similarity(self, ns: NumericSimilarity) -> None:
        self.conn.execute(
            """INSERT OR REPLACE INTO numeric_similarity
               (similarity_id, factor_hash_a, factor_hash_b, correlation, method,
                pair_count, pair_coverage, same_sign, judgment, experiment_id, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            [ns.similarity_id, ns.factor_hash_a, ns.factor_hash_b, ns.correlation,
             ns.method, ns.pair_count, ns.pair_coverage, ns.same_sign,
             ns.judgment, ns.experiment_id, ns.created_at],
        )

    def get_numeric_similarities(self, factor_hash: str) -> list[NumericSimilarity]:
        rows = self.conn.execute(
            """SELECT * FROM numeric_similarity
               WHERE factor_hash_a = ? OR factor_hash_b = ?
               ORDER BY ABS(correlation) DESC""",
            [factor_hash, factor_hash],
        ).fetchall()
        return [self._row_to_similarity(r) for r in rows]

    def _row_to_similarity(self, row: tuple) -> NumericSimilarity:  # type: ignore[type-arg]  # DuckDB row is untyped
        cols = ["similarity_id", "factor_hash_a", "factor_hash_b", "correlation",
                "method", "pair_count", "pair_coverage", "same_sign", "judgment",
                "experiment_id", "created_at"]
        d = dict(zip(cols, row))
        return NumericSimilarity(
            similarity_id=d["similarity_id"], factor_hash_a=d["factor_hash_a"],
            factor_hash_b=d["factor_hash_b"], correlation=d["correlation"] or 0.0,
            method=d["method"] or "pearson", pair_count=d["pair_count"] or 0,
            pair_coverage=d["pair_coverage"] or 0.0,
            same_sign=d["same_sign"] if d["same_sign"] is not None else True,
            judgment=d["judgment"] or "",
            experiment_id=d["experiment_id"] or "", created_at=d["created_at"] or "",
        )

    # ── Statistics ──

    def count_experiments(self) -> int:
        row = self.conn.execute("SELECT COUNT(*) FROM experiments").fetchone()
        assert row is not None
        return int(row[0])

    def count_trials(self) -> int:
        row = self.conn.execute("SELECT COUNT(*) FROM trials").fetchone()
        assert row is not None
        return int(row[0])

    def count_failures(self) -> int:
        row = self.conn.execute("SELECT COUNT(*) FROM failures").fetchone()
        assert row is not None
        return int(row[0])
