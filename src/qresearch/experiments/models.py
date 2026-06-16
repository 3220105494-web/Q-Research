"""Experiments domain models — projects, experiments, trials, lineage, failures, audit."""
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class ExperimentStatus(StrEnum):
    PLANNED = "planned"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    REPRODUCED = "reproduced"
    ARCHIVED = "archived"


class TrialStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CACHED = "cached"
    SKIPPED = "skipped"


class ArtifactType(StrEnum):
    FACTOR_EXPRESSION = "factor_expression"
    FACTOR_VALUES = "factor_values"
    FACTOR_SCORES = "factor_scores"
    LABELS = "labels"
    PORTFOLIO_PLAN = "portfolio_plan"
    BACKTEST_RESULT = "backtest_result"
    VALIDATION_RESULT = "validation_result"
    EXPERIMENT_REPORT = "experiment_report"
    REPRODUCTION_MANIFEST = "reproduction_manifest"
    OTHER = "other"


class FailureScope(StrEnum):
    TEST = "test"
    VALIDATION = "validation"
    PRODUCTION = "production"
    ALL = "all"


class AuditAction(StrEnum):
    CREATED = "created"
    UPDATED = "updated"
    DELETED = "deleted"
    STARTED = "started"
    COMPLETED = "completed"
    FAILED = "failed"
    REPRODUCED = "reproduced"
    COMMENTED = "commented"
    ARCHIVED = "archived"
    UNARCHIVED = "unarchived"


class ResearchProject(BaseModel):
    """Top-level project container grouping related experiments."""
    project_id: str
    name: str
    description: str = ""
    experiments: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ExperimentSpec(BaseModel):
    """Specification for a single experiment — the unit of reproducibility."""
    experiment_id: str
    project_id: str = ""
    name: str
    description: str = ""
    status: ExperimentStatus = ExperimentStatus.PLANNED

    # Config hashes for reproducibility
    data_config_hash: str = ""
    factor_config_hash: str = ""
    evaluation_config_hash: str = ""
    portfolio_config_hash: str = ""
    backtest_config_hash: str = ""
    validation_config_hash: str = ""

    # Factor spec
    factor_expression: str = ""
    factor_hash: str = ""

    # Budget
    max_trials: int = Field(default=10, ge=1)
    min_valid_dates: int = Field(default=30, ge=1)

    # Metadata
    tags: list[str] = Field(default_factory=list)
    research_notes: str = ""
    parent_experiment_id: str | None = None

    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    started_at: str | None = None
    completed_at: str | None = None
    duration_seconds: float | None = None

    # Results summary
    best_trial_id: str | None = None
    best_score: float | None = None
    summary_metrics: dict[str, Any] = Field(default_factory=dict)
    trial_count: int = 0


class TrialRecord(BaseModel):
    """Single trial execution record."""
    trial_id: str
    experiment_id: str
    trial_index: int
    status: TrialStatus = TrialStatus.PENDING

    # Input snapshot
    input_hash: str = ""
    config_snapshot: dict[str, Any] = Field(default_factory=dict)
    candidate_id: str = ""

    # Results
    train_score: float | None = None
    validation_score: float | None = None
    test_score: float | None = None
    scores: dict[str, Any] = Field(default_factory=dict)

    # Artifacts produced
    artifacts: list[str] = Field(default_factory=list)

    # Timing
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    started_at: str | None = None
    completed_at: str | None = None
    duration_seconds: float | None = None

    # Cache info
    cached_from_trial_id: str | None = None
    cache_hit: bool = False

    # Error info
    error_message: str | None = None
    error_traceback: str | None = None


class ArtifactRef(BaseModel):
    """Reference to a produced artifact with integrity fields."""
    artifact_id: str
    experiment_id: str
    trial_id: str = ""
    artifact_type: ArtifactType = ArtifactType.OTHER
    artifact_path: str
    artifact_hash: str = ""
    content_hash: str = ""
    byte_size: int = 0
    schema_version: int = 1
    producer_trial_id: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())

    def validate_integrity(self, actual_size: int | None = None, actual_hash: str | None = None) -> list[str]:
        """Validate artifact integrity. Returns list of issues (empty = valid)."""
        issues: list[str] = []
        if actual_size is not None and actual_size != self.byte_size:
            issues.append(f"Size mismatch: expected {self.byte_size}, got {actual_size}")
        if actual_hash is not None and actual_hash != self.content_hash:
            issues.append(f"Hash mismatch: expected {self.content_hash}, got {actual_hash}")
        return issues


class LineageEdge(BaseModel):
    """Edge in the factor lineage graph: parent → child."""
    edge_id: str
    parent_factor_hash: str
    child_factor_hash: str
    operation: str = ""
    parameters: dict[str, Any] = Field(default_factory=dict)
    experiment_id: str = ""
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    metadata: dict[str, Any] = Field(default_factory=dict)

    def edge_tuple(self) -> tuple[str, str]:
        return (self.parent_factor_hash, self.child_factor_hash)


class FailureRecord(BaseModel):
    """Recorded failure with fingerprint for dedup and memory."""
    failure_id: str
    fingerprint: str
    failure_type: str
    message: str
    traceback: str = ""
    context: dict[str, Any] = Field(default_factory=dict)
    scope: FailureScope = FailureScope.TEST
    experiment_id: str = ""
    trial_id: str = ""
    factor_hash: str = ""

    # Resolution tracking
    resolved: bool = False
    resolution_message: str = ""
    resolved_at: str | None = None

    # Aggregation
    occurrence_count: int = 1
    first_seen_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    last_seen_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    merged_from: list[str] = Field(default_factory=list)
    is_duplicate_of: str | None = None
    total_occurrences_across_duplicates: int = 0

    # Visibility
    visible_to: list[str] = Field(default_factory=list)

    tags: list[str] = Field(default_factory=list)

    def merge_in(self, other: "FailureRecord") -> "FailureRecord":
        """Merge another failure into this one, aggregating counts."""
        self.occurrence_count += other.occurrence_count
        self.total_occurrences_across_duplicates = max(
            self.total_occurrences_across_duplicates, self.occurrence_count
        ) + other.occurrence_count
        if other.last_seen_at > self.last_seen_at:
            self.last_seen_at = other.last_seen_at
        if other.first_seen_at < self.first_seen_at:
            self.first_seen_at = other.first_seen_at
        self.merged_from.append(other.failure_id)
        return self


class AuditEvent(BaseModel):
    """Append-only audit event."""
    event_id: str
    entity_type: str
    entity_id: str
    action: AuditAction
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    actor: str = "system"
    payload: dict[str, Any] = Field(default_factory=dict)
    comment: str = ""


class ExperimentComparison(BaseModel):
    """Result of comparing two experiments."""
    experiment_id_a: str
    experiment_id_b: str
    compatible: bool = True
    config_differences: list[str] = Field(default_factory=list)
    factor_differences: list[str] = Field(default_factory=list)
    data_differences: list[str] = Field(default_factory=list)
    score_differences: dict[str, Any] = Field(default_factory=dict)
    shared_artifacts: list[str] = Field(default_factory=list)
    lineage_distance: int | None = None
    notes: str = ""


class ReproductionManifest(BaseModel):
    """Manifest for reproducing an experiment."""
    manifest_id: str
    experiment_id: str
    config_snapshot: dict[str, Any] = Field(default_factory=dict)
    factor_expression: str = ""
    data_source: str = ""
    required_artifacts: list[str] = Field(default_factory=list)
    step_sequence: list[str] = Field(default_factory=list)
    expected_outputs: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    verified: bool = False
    verified_at: str | None = None
    verification_result: str = ""


class ResolutionStatus(StrEnum):
    OPEN = "open"
    RESOLVED = "resolved"
    RECURRED = "recurred"
    WONT_FIX = "wont_fix"


class FailureOccurrence(BaseModel):
    """Individual failure occurrence — one per event, linked to a FailureRecord."""
    occurrence_id: str
    failure_id: str
    fingerprint: str
    experiment_id: str = ""
    trial_id: str = ""
    candidate_id: str = ""
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    context_delta: dict[str, Any] = Field(default_factory=dict)
    traceback_snippet: str = ""


class NumericSimilarity(BaseModel):
    """Record of a numeric similarity comparison between two factor values."""
    similarity_id: str
    factor_hash_a: str
    factor_hash_b: str
    correlation: float = 0.0
    method: str = "pearson"
    pair_count: int = 0
    pair_coverage: float = 0.0
    same_sign: bool = True
    judgment: str = ""  # NUMERIC_NEAR_DUPLICATE_SAME_SIGN, NUMERIC_NEAR_DUPLICATE_INVERSE_SIGN, or NOT_NEAR_DUPLICATE
    experiment_id: str = ""
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class SchemaMigration(BaseModel):
    """Tracks applied schema migrations."""
    migration_id: str
    schema_version: int
    applied_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    migration_checksum: str = ""
    description: str = ""


class CompatibilityReport(BaseModel):
    """Detailed compatibility report between two experiments."""
    compatible: bool = True
    exact_match_fields: list[str] = Field(default_factory=list)
    mismatch_fields: list[str] = Field(default_factory=list)
    warning_fields: list[str] = Field(default_factory=list)
    judgment: str = "COMPATIBLE"  # COMPATIBLE, NOT_DIRECTLY_COMPARABLE
    details: dict[str, Any] = Field(default_factory=dict)
    experiment_id_a: str = ""
    experiment_id_b: str = ""


class CacheIntegrityError(Exception):
    """Raised when cache/artifact integrity check fails."""
    pass


class TestDataNotAllowedError(Exception):
    """Raised when test-scoped data is used inappropriately."""
    pass


class AuditEventConflictError(Exception):
    """Raised when an audit event with same ID but different payload is written."""
    pass

