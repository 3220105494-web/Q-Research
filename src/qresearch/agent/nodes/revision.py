"""Revision node — LLM proposes factor revisions based on critic feedback."""
from __future__ import annotations

from typing import Any

from qresearch.agent.budgets import BudgetTracker
from qresearch.agent.models import CandidateRevisionProposal
from qresearch.agent.providers.base import LLMProvider, StructuredGenerationRequest
from qresearch.agent.state import ResearchAgentState


def revision_node(
    state: ResearchAgentState,
    llm: LLMProvider,
    budget: BudgetTracker,
) -> dict[str, Any]:
    """Propose factor revisions based on critic's specific failure evidence.

    LLM analyzes critic feedback and proposes modified factor expressions.
    Max iterations enforced by budget.

    Args:
        state: Agent state with critic results and failure evidence.
        llm: LLM provider for structured generation.
        budget: Budget tracker for iteration limits.

    Returns:
        State updates with revised candidate proposals.
    """
    budget.check_llm_call()
    budget.check_iteration()

    final_critic_id = state.get("final_critic_id", "unknown")
    failures = state.get("failure_ids", [])
    warnings = state.get("warning_codes", [])

    resp = llm.generate_structured(StructuredGenerationRequest(
        system_prompt=_REVISION_SYSTEM_PROMPT,
        user_prompt=(
            f"Critic ID: {final_critic_id}\n"
            f"Failures: {failures}\n"
            f"Warnings: {warnings}\n"
            f"Candidates to revise: {state.get('candidate_ids', [])}\n"
            f"Please propose revised factor expressions addressing these issues."
        ),
        output_schema=CandidateRevisionProposal,
        temperature=0.1,
    ))

    updates: dict[str, Any] = {
        "current_stage": "FINAL_REVIEW",
        "llm_call_count": state.get("llm_call_count", 0) + 1,
        "iteration_count": state.get("iteration_count", 0) + 1,
    }

    if resp.success and resp.parsed_output:
        revisions = CandidateRevisionProposal(**resp.parsed_output)
        new_name = revisions.new_proposal.name if hasattr(revisions, 'new_proposal') else f"revised_{state.get('iteration_count', 0)}"
        updates["candidate_ids"] = state.get("candidate_ids", []) + [new_name]
        updates["candidate_count"] = state.get("candidate_count", 0) + 1

    return updates


_REVISION_SYSTEM_PROMPT = """You are a quantitative researcher revising factor expressions.

Given critic feedback, propose revised factor expressions that address the specific failures.

Common fixes:
- HIGH_TURNOVER: increase holding period, add liquidity filter
- TEST_DEGRADATION: reduce complexity, use more robust operators
- COST_SENSITIVE: factor with lower turnover
- LEAKAGE: remove any future-looking terms

Output JSON with:
- original_proposal_id: name of the factor being revised
- new_proposal: {name, expression, expected_direction, rationale}
- revision_reason: what specific critic issue this addresses

IMPORTANT: Never propose expressions using future data."""
