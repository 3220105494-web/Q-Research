"""Pydantic request/response schemas for the API."""
from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field


# ── Health ──────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str = "ok"
    version: str = "1.0.0"
    database: str = "ready"
    artifact_store: str = "ready"
    provider: str = "fake"


class VersionResponse(BaseModel):
    version: str
    python: str


class CapabilitiesResponse(BaseModel):
    providers: list[str]
    data_adapters: list[str]
    critics_enabled: bool
    experiments_enabled: bool
    demo_mode: bool


# ── Research Requests ────────────────────────────────────────────────

class ResearchRequestCreate(BaseModel):
    objective: str = Field(..., min_length=1, max_length=2000)
    market: Literal["CN_A", "US", "CRYPTO", "DEMO"] = "CN_A"
    start_date: date | None = None
    end_date: date | None = None
    holding_period: int = Field(default=5, ge=1, le=60)
    max_candidates: int = Field(default=3, ge=1, le=10)
    max_experiments: int = Field(default=6, ge=1, le=30)
    max_iterations: int = Field(default=3, ge=1, le=5)
    provider: Literal["fake", "deepseek"] = "fake"


class AgentRunResponse(BaseModel):
    agent_run_id: str
    status: str
    current_stage: str
    candidate_count: int
    trial_count: int
    research_objective: str


class AgentEventResponse(BaseModel):
    events: list[dict[str, Any]]
    total: int


# ── Approvals ─────────────────────────────────────────────────────────

class ApprovalDecisionRequest(BaseModel):
    decision: Literal["APPROVED", "REJECTED", "REVISION_REQUESTED"]
    reason: str = Field(default="", max_length=1000)


class ApprovalResponse(BaseModel):
    approval_id: str
    approval_type: str
    decision: str
    subject_hash: str


# ── Experiments ──────────────────────────────────────────────────────

class ExperimentResponse(BaseModel):
    experiment_id: str
    status: str
    factor_name: str | None
    train_rank_ic: float | None
    valid_rank_ic: float | None
    test_rank_ic: float | None


class TrialResponse(BaseModel):
    trial_id: str
    status: str
    factor_hash: str | None


# ── Critics ──────────────────────────────────────────────────────────

class CriticResponse(BaseModel):
    critic_id: str
    decision: str
    blocking_issues: list[dict[str, Any]]
    warnings: list[dict[str, Any]]


class CriticRuleResponse(BaseModel):
    code: str
    description: str
    severity: str
    passed: bool


# ── Reports ──────────────────────────────────────────────────────────

class ReportMetadataResponse(BaseModel):
    report_id: str
    format: str
    generated_at: str | None


# ── Artifacts ────────────────────────────────────────────────────────

class ArtifactMetadataResponse(BaseModel):
    artifact_id: str
    content_type: str
    size_bytes: int | None
    hash_sha256: str | None
