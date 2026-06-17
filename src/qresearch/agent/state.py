"""Agent state — minimal, stable-ID-based, no large data stored."""
from typing import Any

from typing_extensions import TypedDict


class ResearchAgentState(TypedDict, total=False):
    agent_run_id: str
    project_id: str | None
    experiment_id: str | None

    current_stage: str
    status: str

    user_request: str
    research_spec: dict[str, Any] | None
    research_plan: dict[str, Any] | None

    candidate_ids: list[str]
    rejected_candidate_ids: list[str]
    selected_candidate_id: str | None

    split_plan_id: str | None
    walk_forward_id: str | None

    pretest_critic_id: str | None
    final_critic_id: str | None
    report_artifact_ids: list[str]

    approval_requests: list[str]
    approval_decisions: list[str]

    iteration_count: int
    candidate_count: int
    trial_count: int
    llm_call_count: int
    tool_call_count: int

    warning_codes: list[str]
    failure_ids: list[str]

    last_error_code: str | None
    agent_checkpoint_ref: str | None  # renamed from checkpoint_id to avoid LangGraph reserved channel conflict
