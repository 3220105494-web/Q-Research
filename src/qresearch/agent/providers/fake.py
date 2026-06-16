"""Fake LLM Provider — deterministic, no network, configurable for CI testing."""
import uuid
from typing import Any

from qresearch.agent.providers.base import (
    StructuredGenerationRequest,
    StructuredGenerationResponse,
)


class FakeLLMProvider:
    """Deterministic fake provider for CI tests. Configurable behavior."""

    def __init__(
        self,
        return_candidates: list[dict[str, Any]] | None = None,
        return_plan: dict[str, Any] | None = None,
        should_fail: bool = False,
        fail_code: str = "LLM_INVALID_RESPONSE",
        should_timeout: bool = False,
        duplicate_candidates: bool = False,
        leakage_candidate: bool = False,
    ):
        self._return_candidates = return_candidates or []
        self._return_plan = return_plan or {}
        self._should_fail = should_fail
        self._fail_code = fail_code
        self._should_timeout = should_timeout
        self._duplicate_candidates = duplicate_candidates
        self._leakage_candidate = leakage_candidate
        self.call_count = 0

    def generate_structured(
        self,
        request: StructuredGenerationRequest,
    ) -> StructuredGenerationResponse:
        self.call_count += 1

        if self._should_timeout:
            return StructuredGenerationResponse(
                success=False,
                error_code="LLM_TIMEOUT",
            )

        if self._should_fail:
            return StructuredGenerationResponse(
                success=False,
                error_code=self._fail_code,
            )

        # Return appropriate data based on the output schema name
        schema_name = request.output_schema.__name__

        if schema_name == "CandidateProposalBatch":
            candidates = list(self._return_candidates)
            if self._leakage_candidate:
                candidates.append({
                    "name": "leakage_candidate",
                    "hypothesis": "Uses future data",
                    "expression": "RETURN(NEXT_CLOSE,5)",
                    "expected_direction": "positive",
                    "rationale": "Should be rejected by validator",
                })
            if self._duplicate_candidates and len(candidates) >= 1:
                # Add a duplicate with different spacing
                duplicate = dict(candidates[0])
                duplicate["name"] = duplicate.get("name", "") + " variant"
                duplicate["expression"] = duplicate["expression"].replace("(", " ( ").replace(")", " ) ")
                candidates.append(duplicate)

            return StructuredGenerationResponse(
                success=True,
                parsed_output={"candidates": candidates, "strategy_description": "Fake test candidates"},
                model="fake-llm",
                request_id=f"fake_{uuid.uuid4().hex[:8]}",
                token_usage={"prompt_tokens": 100, "completion_tokens": 50},
            )

        if schema_name == "ResearchPlan":
            plan = {
                "objective": request.user_prompt[:100],
                "hypothesis": "Test hypothesis",
                "dataset_id": "test_dataset",
                "universe_description": "CN A-share",
                "candidate_generation_strategy": "momentum_reversal",
                "allowed_factor_fields": ["CLOSE_ADJ", "VOLUME"],
                "allowed_factor_operators": ["CS_RANK", "RETURN", "MA", "STD"],
                "expected_direction_policy": "agent_propose",
                "holding_period_days": [5],
                "walk_forward_config": {"train_sessions": 252},
                "portfolio_config": {"top_k_pct": 0.20},
                "backtest_config": {"initial_cash": 1_000_000},
                "critic_config": {"ruleset_version": "1.0"},
                "candidate_budget": 3,
                "trial_budget": 10,
                "iteration_budget": 2,
                "known_limitations": ["Limited data period"],
            }
            plan.update(self._return_plan)
            return StructuredGenerationResponse(
                success=True,
                parsed_output=plan,
                model="fake-llm",
                request_id=f"fake_{uuid.uuid4().hex[:8]}",
                token_usage={"prompt_tokens": 200, "completion_tokens": 100},
            )

        if schema_name == "CandidateRevisionProposal":
            return StructuredGenerationResponse(
                success=True,
                parsed_output={
                    "original_proposal_id": "orig",
                    "new_proposal": {
                        "name": "revised",
                        "expression": "CS_RANK(RETURN(CLOSE_ADJ,5))",
                        "expected_direction": "positive",
                        "rationale": "Fixed leakage",
                    },
                    "revision_reason": "Fixed validation error",
                },
                model="fake-llm",
                request_id=f"fake_{uuid.uuid4().hex[:8]}",
            )

        if schema_name == "ResearchExplanation":
            return StructuredGenerationResponse(
                success=True,
                parsed_output={
                    "executive_summary": "Research complete.",
                    "hypothesis_assessment": "Supported by evidence.",
                    "key_supporting_evidence": ["Val RankIC > 0"],
                    "key_risks": ["Limited data"],
                    "limitations": ["Short time period"],
                },
                model="fake-llm",
                request_id=f"fake_{uuid.uuid4().hex[:8]}",
            )

        return StructuredGenerationResponse(
            success=False,
            error_code="LLM_INVALID_RESPONSE",
        )

    def reset_counts(self) -> None:
        self.call_count = 0
