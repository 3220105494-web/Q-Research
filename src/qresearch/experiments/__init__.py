"""Experiment tracking, lineage, dedup, failure memory, reproduction, and audit."""

from qresearch.experiments.audit import AuditLogger
from qresearch.experiments.cache import TrialCache
from qresearch.experiments.candidates import CandidateManager, generate_candidate_id
from qresearch.experiments.canonical import (
    are_expressions_equivalent,
    canonical_factor_expression,
    expression_signature,
    extract_operators,
    extract_parameters,
)
from qresearch.experiments.comparison import ExperimentComparer
from qresearch.experiments.dedup import DedupManager, NumericDedup, StructuralDedup
from qresearch.experiments.failures import FailureCapturer
from qresearch.experiments.hashing import (
    artifact_hash,
    compare_hashes,
    config_hash,
    experiment_hash,
    factor_structural_hash,
    failure_fingerprint,
    lineage_hash,
    stable_hash,
    trial_input_hash,
)
from qresearch.experiments.lineage import LineageGraph
from qresearch.experiments.memory import FailureMemory
from qresearch.experiments.models import (
    ArtifactRef,
    ArtifactType,
    AuditAction,
    AuditEvent,
    CacheIntegrityError,
    CompatibilityReport,
    ExperimentComparison,
    ExperimentSpec,
    ExperimentStatus,
    FailureOccurrence,
    FailureRecord,
    FailureScope,
    LineageEdge,
    NumericSimilarity,
    ReproductionManifest,
    ResearchProject,
    ResolutionStatus,
    SchemaMigration,
    TestDataNotAllowedError,
    TrialRecord,
    TrialStatus,
)
from qresearch.experiments.repository import ExperimentRepository
from qresearch.experiments.reproduction import ReproductionManager
from qresearch.experiments.runner import BudgetExceededError, TrialRunner

__all__ = [
    # Models & enums
    "ArtifactRef", "ArtifactType", "AuditAction", "AuditEvent",
    "CacheIntegrityError", "CompatibilityReport",
    "ExperimentComparison", "ExperimentSpec", "ExperimentStatus",
    "FailureOccurrence", "FailureRecord", "FailureScope", "LineageEdge",
    "NumericSimilarity",
    "ReproductionManifest", "ResearchProject", "ResolutionStatus",
    "SchemaMigration", "TestDataNotAllowedError",
    "TrialRecord", "TrialStatus",
    # Hashing
    "artifact_hash", "compare_hashes", "config_hash", "experiment_hash",
    "factor_structural_hash", "failure_fingerprint", "lineage_hash",
    "stable_hash", "trial_input_hash",
    # Canonical
    "are_expressions_equivalent", "canonical_factor_expression",
    "expression_signature", "extract_operators", "extract_parameters",
    # Repository
    "ExperimentRepository",
    # Audit
    "AuditLogger",
    # Cache & Runner
    "TrialCache", "BudgetExceededError", "TrialRunner",
    # Candidates
    "CandidateManager", "generate_candidate_id",
    # Dedup
    "DedupManager", "NumericDedup", "StructuralDedup",
    # Lineage
    "LineageGraph",
    # Failures & Memory
    "FailureCapturer", "FailureMemory",
    # Comparison & Reproduction
    "ExperimentComparer", "ReproductionManager",
]
