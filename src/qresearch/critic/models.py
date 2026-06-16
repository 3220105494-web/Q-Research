"""Critic domain models — deterministic research evaluation framework."""
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field


class CriticMode(StrEnum):
    PRE_TEST = "PRE_TEST"
    FINAL_REVIEW = "FINAL_REVIEW"


class EvidenceScope(StrEnum):
    DATA = "DATA"
    TRAIN = "TRAIN"
    VALIDATION = "VALIDATION"
    TEST = "TEST"
    SYSTEM = "SYSTEM"


class RuleStatus(StrEnum):
    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"
    INCONCLUSIVE = "INCONCLUSIVE"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class RuleSeverity(StrEnum):
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    BLOCKING = "BLOCKING"


class DecisionOutcome(StrEnum):
    READY_FOR_TEST = "READY_FOR_TEST"
    BLOCKED = "BLOCKED"
    PASS = "PASS"
    PASS_WITH_WARNINGS = "PASS_WITH_WARNINGS"
    REJECT = "REJECT"
    INCONCLUSIVE = "INCONCLUSIVE"


class RuleCategory(StrEnum):
    DATA_QUALITY = "data_quality"
    LEAKAGE = "leakage"
    STATISTICS = "statistics"
    FACTOR_BEHAVIOR = "factor_behavior"
    STABILITY = "stability"
    EXECUTION = "execution"
    OVERFITTING = "overfitting"
    REPRODUCIBILITY = "reproducibility"
    RESEARCH_MEMORY = "research_memory"


class CriticConfig(BaseModel):
    """Deterministic critic configuration — all thresholds configurable."""
    ruleset_version: str = "1.0.0"

    # Data thresholds
    min_valid_dates: int = 30
    min_pair_coverage: float = 0.80
    min_assets_per_date: int = 3

    # Directional IC thresholds
    min_validation_directional_rank_ic: float = 0.0
    min_test_directional_rank_ic: float = 0.0

    # Stability thresholds
    max_validation_to_test_absolute_drop: float = 1.0
    max_fold_failure_ratio: float = 0.33
    max_sign_flip_ratio: float = 0.0

    # Execution thresholds
    max_average_one_way_turnover: float = 1.0
    max_total_cost_to_gross_pnl_ratio: float = 0.50
    min_entry_fill_ratio: float = 0.90
    max_unresolved_positions: int = 0

    # Integrity flags
    require_artifact_integrity: bool = True
    require_reproduction_verify: bool = True
    require_test_lock: bool = True


class EvidenceRecord(BaseModel):
    """Single piece of evidence collected by the critic."""
    evidence_id: str
    source_type: str
    source_id: str
    scope: Literal["DATA", "TRAIN", "VALIDATION", "TEST", "SYSTEM"]
    metric_name: str
    value: Any = None
    content_hash: str = ""
    collected_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class RuleResult(BaseModel):
    """Result of a single rule evaluation."""
    rule_code: str
    rule_version: str = "1.0"
    category: str = ""
    status: Literal["PASS", "WARN", "FAIL", "INCONCLUSIVE", "NOT_APPLICABLE"] = "NOT_APPLICABLE"
    severity: Literal["INFO", "WARNING", "ERROR", "BLOCKING"] = "INFO"
    message: str = ""
    evidence_ids: list[str] = Field(default_factory=list)
    observed_value: Any = None
    threshold: Any = None
    comparison: str | None = None
    recommendation: str | None = None


class CriticDecision(BaseModel):
    """Final critic decision for an experiment."""
    critic_id: str
    experiment_id: str
    mode: Literal["PRE_TEST", "FINAL_REVIEW"]
    decision: Literal["READY_FOR_TEST", "BLOCKED", "PASS", "PASS_WITH_WARNINGS", "REJECT", "INCONCLUSIVE"]
    blocking_rule_codes: list[str] = Field(default_factory=list)
    failed_rule_codes: list[str] = Field(default_factory=list)
    warning_rule_codes: list[str] = Field(default_factory=list)
    evidence_hash: str = ""
    critic_config_hash: str = ""
    ruleset_version: str = ""
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class ReportModel(BaseModel):
    """Structured report model — same data for JSON/Markdown/HTML."""
    critic_id: str
    experiment_id: str
    decision: str = ""
    mode: str = ""
    executive_summary: str = ""
    hypothesis: str = ""
    dataset_summary: str = ""
    factor_definition: str = ""
    factor_lineage: str = ""
    data_quality: list[dict[str, Any]] = Field(default_factory=list)
    leakage_rules: list[dict[str, Any]] = Field(default_factory=list)
    train_diagnostics: list[dict[str, Any]] = Field(default_factory=list)
    validation_diagnostics: list[dict[str, Any]] = Field(default_factory=list)
    candidate_selection: dict[str, Any] = Field(default_factory=dict)
    test_results: list[dict[str, Any]] = Field(default_factory=list)
    stability_diagnostics: list[dict[str, Any]] = Field(default_factory=list)
    portfolio_execution: dict[str, Any] = Field(default_factory=dict)
    costs: dict[str, Any] = Field(default_factory=dict)
    failure_memory: list[dict[str, Any]] = Field(default_factory=list)
    reproducibility: list[dict[str, Any]] = Field(default_factory=list)
    rule_matrix: list[dict[str, Any]] = Field(default_factory=list)
    final_decision: str = ""
    known_limitations: list[str] = Field(default_factory=list)
    artifact_references: list[str] = Field(default_factory=list)
    disclaimer: str = (
        "This report is a deterministic research evaluation, not investment advice. "
        "Results depend on the selected data, execution assumptions, costs, and "
        "validation design. Historical or simulated performance does not guarantee "
        "future performance."
    )
    disclaimer_cn: str = (
        "本报告为确定性研究评估，不构成投资建议。结果取决于所选数据、执行假设、成本和"
        "验证设计。历史或模拟业绩不保证未来业绩。"
    )
    generated_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class CriticArtifact(BaseModel):
    """Persisted critic run artifact."""
    critic_id: str
    experiment_id: str
    mode: Literal["PRE_TEST", "FINAL_REVIEW"]
    critic_config_hash: str = ""
    ruleset_version: str = ""
    evidence_hash: str = ""
    decision: str = ""
    blocking_rule_codes: list[str] = Field(default_factory=list)
    failed_rule_codes: list[str] = Field(default_factory=list)
    warning_rule_codes: list[str] = Field(default_factory=list)
    rule_results: list[dict[str, Any]] = Field(default_factory=list)
    evidence_path: str = ""
    rule_results_path: str = ""
    decision_path: str = ""
    report_json_path: str = ""
    report_markdown_path: str = ""
    report_html_path: str = ""
    status: str = "completed"
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    code_version: str = ""
