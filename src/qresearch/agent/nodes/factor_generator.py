"""Factor generator node — LLM proposes factor candidates."""
from __future__ import annotations

from typing import Any

from qresearch.agent.budgets import BudgetExceededError, BudgetTracker
from qresearch.agent.models import CandidateProposalBatch
from qresearch.agent.providers.base import LLMProvider, StructuredGenerationRequest
from qresearch.agent.state import ResearchAgentState


def factor_generator_node(
    state: ResearchAgentState,
    llm: LLMProvider,
    budget: BudgetTracker,
) -> dict[str, Any]:
    """Generate candidate factor expressions via LLM.

    The LLM proposes factor expressions in canonical DSL.
    All validation is performed later by the validator node.

    Args:
        state: Current agent state with research_plan and user_request.
        llm: LLM provider for structured generation.
        budget: Budget tracker for candidate limits.

    Returns:
        State updates with candidate_ids populated.
    """
    budget.check_llm_call()

    plan = state.get("research_plan") or {}
    objective = state.get("user_request", "")
    strategy = plan.get("candidate_generation_strategy", "momentum_reversal")

    resp = llm.generate_structured(StructuredGenerationRequest(
        system_prompt=_FACTOR_GENERATOR_SYSTEM_PROMPT,
        user_prompt=(
            f"Research objective: {objective}\n"
            f"Strategy: {strategy}\n"
            f"Allowed fields: {plan.get('allowed_factor_fields', ['CLOSE_ADJ', 'VOLUME'])}\n"
            f"Allowed operators: {plan.get('allowed_factor_operators', ['CS_RANK', 'RETURN', 'MA', 'STD'])}\n"
            f"Generate up to {plan.get('candidate_budget', 3)} candidate factor expressions."
        ),
        output_schema=CandidateProposalBatch,
        temperature=0.2,
    ))

    updates: dict[str, Any] = {
        "current_stage": "GENERATING_CANDIDATES",
        "llm_call_count": state.get("llm_call_count", 0) + 1,
    }

    if resp.success and resp.parsed_output:
        batch = CandidateProposalBatch(**resp.parsed_output)
        for candidate in batch.candidates:
            try:
                budget.check_candidate()
                updates["candidate_ids"] = state.get("candidate_ids", []) + [candidate.name]
                updates["candidate_count"] = state.get("candidate_count", 0) + 1
            except BudgetExceededError as e:
                updates["failure_ids"] = state.get("failure_ids", []) + [e.code]
                break

        if not updates.get("candidate_ids") and not state.get("candidate_ids"):
            updates["current_stage"] = "BLOCKED"
            updates["failure_ids"] = state.get("failure_ids", []) + ["AGENT_CANDIDATE_BUDGET_EXCEEDED"]
    else:
        updates["warning_codes"] = state.get("warning_codes", []) + ["CANDIDATE_GENERATION_FAILED"]

    return updates


_FACTOR_GENERATOR_SYSTEM_PROMPT = """You are a quantitative factor researcher. Generate candidate factor expressions.

Use the canonical Q-Research DSL with these operators:
- Math: ADD, SUB, MUL, DIV, NEG, ABS, LOG, SIGN, MIN, MAX
- Time-series: REF(x,n), DELTA(x,n), RETURN(x,n), TS_MEAN(x,n), TS_STD(x,n),
  TS_MIN(x,n), TS_MAX(x,n), TS_SUM(x,n), TS_RANK(x,n), TS_CORR(x,y,n), TS_COV(x,y,n), EMA(x,n)
- Cross-sectional: CS_RANK(x), CS_ZSCORE(x), WINSORIZE(x,l,u), NEUTRALIZE(x,g)

Available fields: CLOSE_ADJ, OPEN_ADJ, HIGH_ADJ, LOW_ADJ, VOLUME, AMOUNT, VWAP

CRITICAL RULES:
1. NEVER use future-looking operators: no NEXT_CLOSE, no shift(-1), no centered rolling, no future_return
2. All windows must be positive integers
3. All expressions must compute at time t using only data available at or before time t
4. Factor values at time t must NOT use close price at time t for trading at time t

Output JSON with:
- candidates: list of {name, expression, expected_direction ("positive"/"negative"/"unknown"), rationale}
- strategy_description: brief description of the approach

The DSL is case-insensitive. Use exactly the operator names above."""
