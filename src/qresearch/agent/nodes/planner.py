"""Planner node — generates a structured research plan via LLM."""
from __future__ import annotations

from typing import Any

from qresearch.agent.budgets import BudgetTracker
from qresearch.agent.models import ResearchPlan
from qresearch.agent.providers.base import LLMProvider, StructuredGenerationRequest
from qresearch.agent.state import ResearchAgentState


def planner_node(
    state: ResearchAgentState,
    llm: LLMProvider,
    budget: BudgetTracker,
) -> dict[str, Any]:
    """Generate a structured research plan from the user's objective.

    Uses LLM to propose a plan. The plan is validated against Pydantic schema.
    All numerical operations deferred to deterministic tools.

    Args:
        state: Current agent state with user_request and research_spec.
        llm: LLM provider for structured generation.
        budget: Budget tracker for resource limits.

    Returns:
        State updates with research_plan populated.
    """
    budget.check_llm_call()
    budget.check_iteration()

    user_objective = state.get("user_request", "")
    spec = state.get("research_spec") or {}

    resp = llm.generate_structured(StructuredGenerationRequest(
        system_prompt=_PLANNER_SYSTEM_PROMPT,
        user_prompt=f"Research objective: {user_objective}\nSpec: {spec}",
        output_schema=ResearchPlan,
        temperature=0.1,
    ))

    updates: dict[str, Any] = {
        "current_stage": "PLAN_PROPOSED",
        "llm_call_count": state.get("llm_call_count", 0) + 1,
        "iteration_count": state.get("iteration_count", 0) + 1,
    }

    if resp.success and resp.parsed_output:
        plan = ResearchPlan(**resp.parsed_output)
        updates["research_plan"] = plan.model_dump()
    else:
        updates["warning_codes"] = state.get("warning_codes", []) + ["PLAN_GENERATION_FAILED"]
        updates["failure_ids"] = state.get("failure_ids", []) + ["AGENT_PLAN_FAILED"]

    # Check if approval is required
    if spec.get("require_human_plan_approval", True):
        updates["current_stage"] = "WAITING_PLAN_APPROVAL"
        updates["status"] = "waiting_approval"

    return updates


_PLANNER_SYSTEM_PROMPT = """You are a quantitative research planner. Generate a structured research plan.

Your job is to propose a plan — you do NOT execute calculations.
All metrics, backtests, and evaluations are performed by deterministic tools.

Output a JSON object with these fields:
- objective: concise description of the research goal
- hypothesis: what you expect to find and why
- dataset_id: which dataset to use
- universe_description: market and stock universe
- candidate_generation_strategy: e.g., "momentum_reversal", "value", "quality"
- allowed_factor_fields: list of allowed DSL fields (e.g., CLOSE_ADJ, VOLUME)
- allowed_factor_operators: list of allowed operators (e.g., CS_RANK, RETURN, MA)
- expected_direction_policy: "agent_propose" or "user_specify"
- holding_period_days: list of holding periods to test
- walk_forward_config: {"train_sessions": number_of_sessions}
- portfolio_config: {"top_k_pct": fraction_in_top_bucket}
- backtest_config: {"initial_cash": starting_cash_amount}
- critic_config: {"ruleset_version": "1.0"}
- candidate_budget: max number of candidates (1-5)
- trial_budget: max number of trials (1-20)
- iteration_budget: max revision iterations (1-3)
- known_limitations: list of known data or methodology limitations

IMPORTANT: Do NOT propose strategies that use future data (NEXT_CLOSE, lead, shift(-1)).
All factors must be computable from historical data only."""
