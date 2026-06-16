"""Agent domain models — research request, plan, proposals, budgets, approvals."""
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field


class AgentStage(StrEnum):
    CREATED = "CREATED"
    INTAKE = "INTAKE"
    PLAN_PROPOSED = "PLAN_PROPOSED"
    WAITING_PLAN_APPROVAL = "WAITING_PLAN_APPROVAL"
    MEMORY_REVIEW = "MEMORY_REVIEW"
    GENERATING_CANDIDATES = "GENERATING_CANDIDATES"
    VALIDATING_CANDIDATES = "VALIDATING_CANDIDATES"
    RUNNING_RESEARCH = "RUNNING_RESEARCH"
    PRETEST_REVIEW = "PRETEST_REVIEW"
    WAITING_TEST_APPROVAL = "WAITING_TEST_APPROVAL"
    TESTING = "TESTING"
    FINAL_REVIEW = "FINAL_REVIEW"
    REPORTING = "REPORTING"
    COMPLETED = "COMPLETED"
    BLOCKED = "BLOCKED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class AgentStatus(StrEnum):
    RUNNING = "running"
    WAITING_APPROVAL = "waiting_approval"
    COMPLETED = "completed"
    BLOCKED = "blocked"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ProviderType(StrEnum):
    DEEPSEEK = "deepseek"
    FAKE = "fake"


class ApprovalType(StrEnum):
    RESEARCH_PLAN = "RESEARCH_PLAN"
    TEST_ACCESS = "TEST_ACCESS"


class ApprovalDecision(StrEnum):
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    REVISION_REQUESTED = "REVISION_REQUESTED"


class ResearchRequest(BaseModel):
    """Structured research request parsed from natural language."""
    objective: str
    market: Literal["CN_A"] = "CN_A"
    dataset_id: str | None = None
    hypothesis: str = ""
    preferred_factor_family: list[str] = Field(default_factory=list)
    holding_period_days: list[int] = Field(default_factory=lambda: [5])
    expected_direction: Literal["positive", "negative", "agent_propose"] = "agent_propose"
    max_candidates: int = 5
    max_trials: int = 30
    max_iterations: int = 3
    require_human_plan_approval: bool = True
    require_human_test_approval: bool = True


class ResearchPlan(BaseModel):
    """LLM-generated research plan — human-approved before execution."""
    objective: str
    hypothesis: str
    dataset_id: str = ""
    universe_description: str = ""
    candidate_generation_strategy: str = ""
    allowed_factor_fields: list[str] = Field(default_factory=list)
    allowed_factor_operators: list[str] = Field(default_factory=list)
    expected_direction_policy: str = ""
    holding_period_days: list[int] = Field(default_factory=list)
    walk_forward_config: dict[str, Any] = Field(default_factory=dict)
    portfolio_config: dict[str, Any] = Field(default_factory=dict)
    backtest_config: dict[str, Any] = Field(default_factory=dict)
    critic_config: dict[str, Any] = Field(default_factory=dict)
    candidate_budget: int = 5
    trial_budget: int = 30
    iteration_budget: int = 3
    known_limitations: list[str] = Field(default_factory=list)


class CandidateProposal(BaseModel):
    """LLM-proposed factor candidate."""
    proposal_id: str = ""
    name: str
    hypothesis: str = ""
    expression: str
    expected_direction: Literal["positive", "negative"]
    rationale: str = ""
    parent_factor_hash: str | None = None
    transformation_type: str | None = None


class CandidateProposalBatch(BaseModel):
    """Batch of candidate proposals from LLM."""
    candidates: list[CandidateProposal] = Field(default_factory=list)
    strategy_description: str = ""


class ResearchMemorySummary(BaseModel):
    """Structured memory summary for LLM context."""
    exact_duplicates: list[str] = Field(default_factory=list)
    numeric_duplicates: list[str] = Field(default_factory=list)
    known_blocking_patterns: list[str] = Field(default_factory=list)
    known_warnings: list[str] = Field(default_factory=list)
    lineage_examples: list[str] = Field(default_factory=list)


class CandidateRevisionProposal(BaseModel):
    """Revised candidate after validation failure."""
    original_proposal_id: str
    new_proposal: CandidateProposal
    revision_reason: str = ""
    changes_made: str = ""


class ResearchExplanation(BaseModel):
    """LLM-generated explanation of results — must cite structured report."""
    executive_summary: str
    hypothesis_assessment: str
    key_supporting_evidence: list[str] = Field(default_factory=list)
    key_risks: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class AgentBudget(BaseModel):
    """Resource budgets for agent execution."""
    max_llm_calls: int = 20
    max_tool_calls: int = 100
    max_candidates: int = 5
    max_trials: int = 30
    max_iterations: int = 3
    max_retries_per_node: int = 2


class ApprovalRecord(BaseModel):
    """Immutable approval record."""
    approval_id: str
    agent_run_id: str
    approval_type: Literal["RESEARCH_PLAN", "TEST_ACCESS"]
    subject_hash: str
    decision: Literal["APPROVED", "REJECTED", "REVISION_REQUESTED"]
    actor: str = "human"
    reason: str | None = None
    decided_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class ToolCallRecord(BaseModel):
    """Record of a single tool invocation by the agent."""
    tool_call_id: str
    agent_run_id: str
    tool_name: str
    input_hash: str = ""
    output_hash: str | None = None
    status: Literal["STARTED", "COMPLETED", "FAILED", "BLOCKED", "CACHED"] = "STARTED"
    error_code: str | None = None
    started_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    completed_at: str | None = None


class AgentRunArtifact(BaseModel):
    """Persisted agent run artifact."""
    agent_run_id: str
    graph_version: str = "1.0"
    provider: str = ""
    model: str = ""
    provider_config_hash: str = ""
    prompt_registry_version: str = ""
    prompt_hashes: list[str] = Field(default_factory=list)
    project_id: str = ""
    experiment_id: str = ""
    dataset_id: str = ""
    research_request_hash: str = ""
    research_plan_hash: str = ""
    candidate_ids: list[str] = Field(default_factory=list)
    selected_candidate_id: str = ""
    pretest_critic_id: str = ""
    test_approval_id: str = ""
    final_critic_id: str = ""
    report_artifact_ids: list[str] = Field(default_factory=list)
    llm_call_count: int = 0
    tool_call_count: int = 0
    trial_count: int = 0
    iteration_count: int = 0
    checkpoint_ids: list[str] = Field(default_factory=list)
    approval_ids: list[str] = Field(default_factory=list)
    failure_ids: list[str] = Field(default_factory=list)
    warning_codes: list[str] = Field(default_factory=list)
    status: str = "CREATED"
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    completed_at: str | None = None
    code_version: str = ""
