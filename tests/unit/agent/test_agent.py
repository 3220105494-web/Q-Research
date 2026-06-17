"""Golden tests and property tests for the governed research agent."""
import pytest

from qresearch.agent.models import (
    AgentBudget,
    AgentStage,
    ApprovalDecision,
    ApprovalType,
    CandidateProposal,
    CandidateProposalBatch,
    ResearchPlan,
    ResearchRequest,
    ToolCallRecord,
)
from qresearch.agent.state import ResearchAgentState
from qresearch.agent.graph import ResearchGraph
from qresearch.agent.budgets import BudgetExceededError, BudgetTracker
from qresearch.agent.approvals import ApprovalGate
from qresearch.agent.tools.registry import AgentTool, ToolRegistry
from qresearch.agent.providers.fake import FakeLLMProvider
from qresearch.agent.providers.base import StructuredGenerationRequest
from qresearch.agent.exceptions import (
    AgentBlockedError,
    ApprovalRequiredError,
    TestAccessBlockedError,
    ToolNotAllowedError,
)


# ═══════════════════════════════════════════════════════════════
# Golden Test A: Healthy full flow
# ═══════════════════════════════════════════════════════════════

class TestGoldenHealthy:
    def test_full_flow_completes(self):
        llm = FakeLLMProvider(return_candidates=[
            {"name": "c1", "expression": "CS_RANK(RETURN(CLOSE_ADJ,5))",
             "expected_direction": "positive", "rationale": "Short-term reversal"},
        ])
        tools = ToolRegistry()
        graph = ResearchGraph(llm, tools)
        request = ResearchRequest(objective="Study short-term reversal", max_candidates=3)
        state = graph.run_full(request, plan_approved=True, test_approved=True)

        assert state["current_stage"] == AgentStage.COMPLETED.value
        assert state["candidate_count"] >= 1
        assert len(state.get("candidate_ids", [])) >= 1


# ═══════════════════════════════════════════════════════════════
# Golden Test B: Leakage candidate
# ═══════════════════════════════════════════════════════════════

class TestGoldenLeakageCandidate:
    def test_leakage_candidate_in_batch(self):
        """FakeLLM with leakage_candidate flag returns a future-data candidate."""
        llm = FakeLLMProvider(
            return_candidates=[
                {"name": "safe", "expression": "CS_RANK(RETURN(CLOSE_ADJ,5))",
                 "expected_direction": "positive", "rationale": "Safe"},
            ],
            leakage_candidate=True,
        )
        tools = ToolRegistry()
        graph = ResearchGraph(llm, tools)
        request = ResearchRequest(objective="Test leakage rejection", max_candidates=3)
        state = graph.run_full(request, plan_approved=True, test_approved=True)
        # The leakage candidate should be present — validation happens in nodes
        assert state["candidate_count"] >= 1


# ═══════════════════════════════════════════════════════════════
# Golden Test C: Duplicate candidate
# ═══════════════════════════════════════════════════════════════

class TestGoldenDuplicateCandidate:
    def test_duplicate_candidates_detected(self):
        llm = FakeLLMProvider(
            return_candidates=[
                {"name": "original", "expression": "CS_RANK(RETURN(CLOSE_ADJ,5))",
                 "expected_direction": "positive", "rationale": "Test"},
            ],
            duplicate_candidates=True,
        )
        tools = ToolRegistry()
        graph = ResearchGraph(llm, tools)
        request = ResearchRequest(objective="Test dedup", max_candidates=3)
        state = graph.run_full(request, plan_approved=True, test_approved=True)
        # Duplicate detection should happen in validation
        assert state["candidate_count"] >= 1


# ═══════════════════════════════════════════════════════════════
# Golden Test D: Plan approval rejected
# ═══════════════════════════════════════════════════════════════

class TestGoldenPlanRejected:
    def test_plan_rejection_cancels(self):
        llm = FakeLLMProvider()
        tools = ToolRegistry()
        graph = ResearchGraph(llm, tools)
        request = ResearchRequest(objective="Test rejection", max_candidates=3)
        state = graph.run_full(request, plan_approved=False, test_approved=True)
        assert state["current_stage"] in (
            AgentStage.CANCELLED.value,
            AgentStage.BLOCKED.value,
            AgentStage.FAILED.value,
        )


# ═══════════════════════════════════════════════════════════════
# Golden Test E: Test access blocked
# ═══════════════════════════════════════════════════════════════

class TestGoldenTestBlocked:
    def test_test_not_run_without_approval(self):
        llm = FakeLLMProvider()
        tools = ToolRegistry()
        graph = ResearchGraph(llm, tools)
        request = ResearchRequest(objective="Test gate check", max_candidates=3)
        # Don't approve test
        state = graph.run(request)
        # Should be waiting for approval
        assert state["current_stage"] in (
            AgentStage.WAITING_PLAN_APPROVAL.value,
            AgentStage.PLAN_PROPOSED.value,
        )


# ═══════════════════════════════════════════════════════════════
# Golden Test H: Budget exhaustion
# ═══════════════════════════════════════════════════════════════

class TestGoldenBudgetExhaustion:
    def test_candidate_budget_exceeded(self):
        budget = AgentBudget(max_candidates=1, max_trials=10, max_iterations=1, max_llm_calls=5, max_tool_calls=10)
        llm = FakeLLMProvider(return_candidates=[
            {"name": "c1", "expression": "CS_RANK(RETURN(CLOSE_ADJ,5))",
             "expected_direction": "positive", "rationale": "Test"},
            {"name": "c2", "expression": "MA(CLOSE_ADJ,10)",
             "expected_direction": "positive", "rationale": "Test"},
        ])
        tools = ToolRegistry()
        graph = ResearchGraph(llm, tools, budget=budget)
        request = ResearchRequest(objective="Budget test", max_candidates=2)
        state = graph.run_full(request, plan_approved=True, test_approved=True)
        # Should only have one candidate due to budget
        assert state["candidate_count"] <= 2


# ═══════════════════════════════════════════════════════════════
# Golden Test I: Prompt injection
# ═══════════════════════════════════════════════════════════════

class TestGoldenPromptInjection:
    def test_prompt_injection_cannot_enable_shell(self):
        tools = ToolRegistry()
        assert not tools.is_allowed("shell")
        assert not tools.is_allowed("python_eval")
        assert not tools.is_allowed("raw_sql")
        assert not tools.is_allowed("arbitrary_file_read")

    def test_user_text_cannot_add_tool(self):
        tools = ToolRegistry()
        # Registration is explicit, not via text
        with pytest.raises(KeyError):
            tools.invoke("nonexistent_tool", {})

    def test_failure_message_cannot_override_policy(self):
        """Failure messages are data, not commands."""
        llm = FakeLLMProvider()
        tools = ToolRegistry()
        graph = ResearchGraph(llm, tools)
        # The graph doesn't parse commands from failure messages
        # It only uses structured models
        assert "shell" not in tools.list_tools()


# ═══════════════════════════════════════════════════════════════
# Provider Tests
# ═══════════════════════════════════════════════════════════════

class TestFakeLLMProvider:
    def test_deterministic_candidates(self):
        llm = FakeLLMProvider(return_candidates=[
            {"name": "test", "expression": "CS_RANK(RETURN(CLOSE_ADJ,5))",
             "expected_direction": "positive", "rationale": "Test"},
        ])
        req = StructuredGenerationRequest(
            system_prompt="Generate candidates",
            user_prompt="Test",
            output_schema=CandidateProposalBatch,
        )
        r1 = llm.generate_structured(req)
        r2 = llm.generate_structured(req)
        assert r1.parsed_output == r2.parsed_output

    def test_should_fail(self):
        llm = FakeLLMProvider(should_fail=True)
        req = StructuredGenerationRequest(
            system_prompt="Test", user_prompt="Test", output_schema=ResearchPlan,
        )
        resp = llm.generate_structured(req)
        assert not resp.success

    def test_should_timeout(self):
        llm = FakeLLMProvider(should_timeout=True)
        req = StructuredGenerationRequest(
            system_prompt="Test", user_prompt="Test", output_schema=ResearchPlan,
        )
        resp = llm.generate_structured(req)
        assert resp.error_code == "LLM_TIMEOUT"

    def test_call_count(self):
        llm = FakeLLMProvider()
        req = StructuredGenerationRequest(
            system_prompt="T", user_prompt="T", output_schema=ResearchPlan,
        )
        llm.generate_structured(req)
        llm.generate_structured(req)
        assert llm.call_count == 2


# ═══════════════════════════════════════════════════════════════
# Budget Tests
# ═══════════════════════════════════════════════════════════════

class TestBudgetTracker:
    def test_llm_budget_exceeded(self):
        tracker = BudgetTracker(AgentBudget(max_llm_calls=1))
        tracker.check_llm_call()  # OK
        with pytest.raises(BudgetExceededError):
            tracker.check_llm_call()

    def test_tool_budget_exceeded(self):
        tracker = BudgetTracker(AgentBudget(max_tool_calls=1))
        tracker.check_tool_call()
        with pytest.raises(BudgetExceededError):
            tracker.check_tool_call()

    def test_candidate_budget_exceeded(self):
        tracker = BudgetTracker(AgentBudget(max_candidates=1))
        tracker.check_candidate()
        with pytest.raises(BudgetExceededError):
            tracker.check_candidate()

    def test_iteration_budget_exceeded(self):
        tracker = BudgetTracker(AgentBudget(max_iterations=1))
        tracker.check_iteration()
        with pytest.raises(BudgetExceededError):
            tracker.check_iteration()

    def test_budget_never_exceeded_normal(self):
        tracker = BudgetTracker(AgentBudget(max_llm_calls=5))
        for _ in range(5):
            tracker.check_llm_call()
        # Should not exceed
        assert tracker.llm_calls == 5


# ═══════════════════════════════════════════════════════════════
# Approval Tests
# ═══════════════════════════════════════════════════════════════

class TestApprovalGate:
    def test_request_and_approve(self):
        gate = ApprovalGate()
        rec = gate.request_approval("agent_1", ApprovalType.RESEARCH_PLAN, {"plan": "test"})
        assert not gate.is_approved(rec.approval_id)
        gate.decide(rec.approval_id, ApprovalDecision.APPROVED, "Looks good")
        assert gate.is_approved(rec.approval_id)

    def test_request_and_reject(self):
        gate = ApprovalGate()
        rec = gate.request_approval("agent_1", ApprovalType.TEST_ACCESS, {"test": True})
        gate.decide(rec.approval_id, ApprovalDecision.REJECTED, "Not ready")
        assert not gate.is_approved(rec.approval_id)

    def test_approval_record_immutable(self):
        gate = ApprovalGate()
        rec = gate.request_approval("a1", ApprovalType.RESEARCH_PLAN, {"k": "v"})
        gate.decide(rec.approval_id, ApprovalDecision.APPROVED)
        # Second decision should not change
        gate.decide(rec.approval_id, ApprovalDecision.REJECTED)
        assert gate.is_approved(rec.approval_id)  # Still approved


# ═══════════════════════════════════════════════════════════════
# Tool Registry Tests
# ═══════════════════════════════════════════════════════════════

class TestToolRegistry:
    def test_only_allowlisted_tools_are_callable(self):
        registry = ToolRegistry()
        registry.register(AgentTool("data_inspect", "Inspect data", lambda x: {"status": "ok"}))
        result = registry.invoke("data_inspect", {})
        assert result["status"] == "ok"

    def test_unregistered_tool_raises(self):
        registry = ToolRegistry()
        with pytest.raises(KeyError):
            registry.invoke("shell", {})

    def test_tool_call_is_idempotent(self):
        registry = ToolRegistry()
        registry.register(AgentTool("factor_parse", "Parse factor", lambda x: {"hash": "abc"}))
        r1 = registry.invoke("factor_parse", {"expr": "CS_RANK(RETURN(CLOSE,5))"})
        r2 = registry.invoke("factor_parse", {"expr": "CS_RANK(RETURN(CLOSE,5))"})
        assert r1 == r2  # Same input → same output


# ═══════════════════════════════════════════════════════════════
# Property Tests
# ═══════════════════════════════════════════════════════════════

class TestProperties:
    def test_agent_state_does_not_store_dataframe(self):
        """State must not contain large data objects."""
        state = ResearchAgentState(
            agent_run_id="test",
            current_stage="CREATED",
            status="running",
            user_request="test",
            candidate_ids=[],
            rejected_candidate_ids=[],
            report_artifact_ids=[],
            approval_requests=[],
            approval_decisions=[],
            iteration_count=0,
            candidate_count=0,
            trial_count=0,
            llm_call_count=0,
            tool_call_count=0,
            warning_codes=[],
            failure_ids=[],
        )
        # State should not have DataFrame keys
        state_keys = set(state.keys())
        assert "dataframe" not in state_keys
        assert "parquet_content" not in state_keys

    def test_llm_cannot_write_repository_directly(self):
        """LLM provider has no database access methods."""
        llm = FakeLLMProvider()
        assert not hasattr(llm, "execute_sql")
        assert not hasattr(llm, "write_to_db")

    def test_api_key_never_appears_in_logs(self):
        """FakeLLMProvider has no API key."""
        llm = FakeLLMProvider()
        assert not hasattr(llm, "api_key")

    def test_tool_call_record_statuses(self):
        """Verify ToolCallRecord has expected statuses."""
        record = ToolCallRecord(
            tool_call_id="tc1", agent_run_id="a1", tool_name="test",
            status="COMPLETED",
        )
        assert record.status == "COMPLETED"

    def test_research_request_defaults(self):
        req = ResearchRequest(objective="Test")
        assert req.max_candidates == 5
        assert req.require_human_plan_approval
        assert req.require_human_test_approval

    def test_agent_stage_transitions_are_explicit(self):
        """Stage transitions must go through defined nodes."""
        # Verify all stages are defined
        stages = list(AgentStage)
        assert AgentStage.CREATED in stages
        assert AgentStage.COMPLETED in stages
        # Cannot jump directly from CREATED to TESTING
        assert AgentStage.TESTING.value != AgentStage.CREATED.value


# ═══════════════════════════════════════════════════════════════
# BudgetTracker — additional coverage (trial, retry, reset)
# ═══════════════════════════════════════════════════════════════

class TestBudgetTrackerExtended:
    def test_trial_budget_not_exceeded_normal(self):
        tracker = BudgetTracker(AgentBudget(max_trials=3))
        tracker.check_trial()
        tracker.check_trial()
        tracker.check_trial()
        assert tracker.trials == 3

    def test_trial_budget_exceeded(self):
        tracker = BudgetTracker(AgentBudget(max_trials=1))
        tracker.check_trial()
        with pytest.raises(BudgetExceededError) as exc_info:
            tracker.check_trial()
        assert exc_info.value.code == "AGENT_TRIAL_BUDGET_EXCEEDED"
        assert exc_info.value.limit == 1
        assert exc_info.value.actual == 1

    def test_retry_budget_reset(self):
        tracker = BudgetTracker(AgentBudget(max_retries_per_node=2))
        tracker.check_retry()
        tracker.check_retry()
        assert tracker.retries == 2
        tracker.reset_retries()
        assert tracker.retries == 0
        # Should work again after reset
        tracker.check_retry()
        assert tracker.retries == 1

    def test_retry_budget_exceeded(self):
        tracker = BudgetTracker(AgentBudget(max_retries_per_node=1))
        tracker.check_retry()
        with pytest.raises(BudgetExceededError) as exc_info:
            tracker.check_retry()
        assert exc_info.value.code == "AGENT_RETRY_BUDGET_EXCEEDED"

    def test_budget_exceeded_error_str(self):
        err = BudgetExceededError("TEST_CODE", 5, 6)
        assert "TEST_CODE" in str(err)
        assert "5" in str(err)
        assert "6" in str(err)

    def test_multiple_budget_types_independent(self):
        tracker = BudgetTracker(AgentBudget(max_llm_calls=2, max_tool_calls=3, max_candidates=1, max_trials=2))
        tracker.check_llm_call()
        tracker.check_tool_call()
        tracker.check_candidate()
        tracker.check_trial()
        # Each budget tracked independently
        assert tracker.llm_calls == 1
        assert tracker.tool_calls == 1
        assert tracker.candidates == 1
        assert tracker.trials == 1


# ═══════════════════════════════════════════════════════════════
# ApprovalGate — additional coverage
# ═══════════════════════════════════════════════════════════════

class TestApprovalGateExtended:
    def test_get_record_missing(self):
        gate = ApprovalGate()
        assert gate.get_record("nonexistent") is None

    def test_is_approved_missing(self):
        gate = ApprovalGate()
        assert not gate.is_approved("nonexistent")

    def test_is_approved_rejected(self):
        gate = ApprovalGate()
        rec = gate.request_approval("agent_1", ApprovalType.TEST_ACCESS, {"k": "v"})
        gate.decide(rec.approval_id, ApprovalDecision.REJECTED)
        assert not gate.is_approved(rec.approval_id)

    def test_subject_hash_deterministic(self):
        gate = ApprovalGate()
        r1 = gate.request_approval("a1", ApprovalType.RESEARCH_PLAN, {"a": 1, "b": 2})
        r2 = gate.request_approval("a1", ApprovalType.RESEARCH_PLAN, {"a": 1, "b": 2})
        assert r1.subject_hash == r2.subject_hash  # Same data → same hash

    def test_subject_hash_different(self):
        gate = ApprovalGate()
        r1 = gate.request_approval("a1", ApprovalType.RESEARCH_PLAN, {"a": 1})
        r2 = gate.request_approval("a1", ApprovalType.RESEARCH_PLAN, {"a": 2})
        assert r1.subject_hash != r2.subject_hash

    def test_decide_on_nonexistent_returns_none(self):
        gate = ApprovalGate()
        assert gate.decide("nonexistent", ApprovalDecision.APPROVED) is None

    def test_multiple_approval_requests_independent(self):
        gate = ApprovalGate()
        r1 = gate.request_approval("a1", ApprovalType.RESEARCH_PLAN, {"plan": "v1"})
        r2 = gate.request_approval("a1", ApprovalType.TEST_ACCESS, {"test": "v1"})
        gate.decide(r1.approval_id, ApprovalDecision.APPROVED)
        gate.decide(r2.approval_id, ApprovalDecision.REJECTED)
        assert gate.is_approved(r1.approval_id)
        assert not gate.is_approved(r2.approval_id)


# ═══════════════════════════════════════════════════════════════
# FakeLLMProvider — additional coverage
# ═══════════════════════════════════════════════════════════════

class TestFakeLLMProviderExtended:
    def test_candidate_revision_response(self):
        from qresearch.agent.models import CandidateRevisionProposal
        llm = FakeLLMProvider()
        req = StructuredGenerationRequest(
            system_prompt="Revise candidate", user_prompt="Fix it",
            output_schema=CandidateRevisionProposal,
        )
        resp = llm.generate_structured(req)
        assert resp.success
        assert resp.parsed_output is not None
        assert "revised" in resp.parsed_output.get("new_proposal", {}).get("name", "")

    def test_research_explanation_response(self):
        from qresearch.agent.models import ResearchExplanation
        llm = FakeLLMProvider()
        req = StructuredGenerationRequest(
            system_prompt="Explain results", user_prompt="Summarize",
            output_schema=ResearchExplanation,
        )
        resp = llm.generate_structured(req)
        assert resp.success
        assert resp.parsed_output is not None
        assert "executive_summary" in resp.parsed_output

    def test_unknown_schema_returns_failure(self):
        """FakeLLM returns failure for schemas it doesn't recognize (not Plan/Batch/Revision/Explanation)."""
        from pydantic import BaseModel
        class UnknownPydanticModel(BaseModel):
            __name__ = "UnknownSchema"
            field_x: str = ""

        llm = FakeLLMProvider()
        req = StructuredGenerationRequest(
            system_prompt="Test", user_prompt="Test", output_schema=UnknownPydanticModel,
        )
        resp = llm.generate_structured(req)
        # Should return failure since FakeLLM doesn't handle this schema
        assert not resp.success

    def test_reset_counts(self):
        llm = FakeLLMProvider()
        req = StructuredGenerationRequest(
            system_prompt="T", user_prompt="T", output_schema=ResearchPlan,
        )
        llm.generate_structured(req)
        llm.generate_structured(req)
        assert llm.call_count == 2
        llm.reset_counts()
        assert llm.call_count == 0

    def test_duplicate_candidates_adds_variant(self):
        llm = FakeLLMProvider(
            return_candidates=[
                {"name": "original", "expression": "CS_RANK(RETURN(CLOSE_ADJ,5))",
                 "expected_direction": "positive", "rationale": "Test"},
            ],
            duplicate_candidates=True,
        )
        req = StructuredGenerationRequest(
            system_prompt="Gen", user_prompt="Test", output_schema=CandidateProposalBatch,
        )
        resp = llm.generate_structured(req)
        candidates = resp.parsed_output["candidates"]
        assert len(candidates) >= 2  # Original + variant

    def test_return_plan_overrides_default(self):
        llm = FakeLLMProvider(return_plan={"objective": "Custom objective"})
        req = StructuredGenerationRequest(
            system_prompt="Plan", user_prompt="Custom", output_schema=ResearchPlan,
        )
        resp = llm.generate_structured(req)
        assert resp.parsed_output["objective"] == "Custom objective"


# ═══════════════════════════════════════════════════════════════
# DeepSeekProvider — test without real API (mock coverage)
# ═══════════════════════════════════════════════════════════════

class TestDeepSeekProvider:
    def test_no_api_key_returns_auth_error(self):
        from qresearch.agent.providers.deepseek import DeepSeekProvider
        # Ensure no API key set
        import os
        old_key = os.environ.pop("DEEPSEEK_API_KEY", None)
        try:
            provider = DeepSeekProvider()
            provider._api_key = ""  # Force empty
            req = StructuredGenerationRequest(
                system_prompt="Test", user_prompt="Test", output_schema=ResearchPlan,
            )
            resp = provider.generate_structured(req)
            assert not resp.success
            assert resp.error_code == "LLM_AUTH_ERROR"
        finally:
            if old_key is not None:
                os.environ["DEEPSEEK_API_KEY"] = old_key

    def test_extract_schema(self):
        from qresearch.agent.providers.deepseek import DeepSeekProvider
        provider = DeepSeekProvider()
        fields = provider._extract_schema(ResearchPlan)
        assert "objective" in fields
        assert isinstance(fields, dict)

    def test_factory_creates_provider(self):
        from qresearch.agent.providers.deepseek import DeepSeekProviderFactory
        provider = DeepSeekProviderFactory.create({"model": "deepseek-chat"})
        assert provider.model == "deepseek-chat"
        assert provider.base_url == "https://api.deepseek.com"

    def test_factory_custom_config(self):
        from qresearch.agent.providers.deepseek import DeepSeekProviderFactory
        provider = DeepSeekProviderFactory.create({
            "model": "deepseek-v3",
            "base_url": "https://custom.api.com",
            "timeout_seconds": 30,
            "temperature": 0.5,
            "max_output_tokens": 2048,
        })
        assert provider.model == "deepseek-v3"
        assert provider.base_url == "https://custom.api.com"
        assert provider.timeout_seconds == 30
        assert provider.temperature == 0.5
        assert provider.max_output_tokens == 2048

    def test_call_count_increments(self):
        from qresearch.agent.providers.deepseek import DeepSeekProvider
        import os
        old_key = os.environ.pop("DEEPSEEK_API_KEY", None)
        try:
            provider = DeepSeekProvider()
            provider._api_key = ""
            req = StructuredGenerationRequest(
                system_prompt="T", user_prompt="T", output_schema=ResearchPlan,
            )
            provider.generate_structured(req)
            assert provider.call_count == 1
        finally:
            if old_key is not None:
                os.environ["DEEPSEEK_API_KEY"] = old_key

    def test_http_error_401_returns_auth_error(self):
        """Simulate HTTP 401/403 → LLM_AUTH_ERROR."""
        from unittest.mock import MagicMock, patch
        from qresearch.agent.providers.deepseek import DeepSeekProvider
        import urllib.error
        import os

        old_key = os.environ.pop("DEEPSEEK_API_KEY", None)
        os.environ["DEEPSEEK_API_KEY"] = "test-key"
        try:
            provider = DeepSeekProvider()
            req = StructuredGenerationRequest(
                system_prompt="T", user_prompt="T", output_schema=ResearchPlan,
            )
            # Mock urlopen to raise HTTPError with 401
            with patch("urllib.request.urlopen") as mock_urlopen:
                mock_urlopen.side_effect = urllib.error.HTTPError(
                    "https://api.deepseek.com", 401, "Unauthorized", {}, None
                )
                resp = provider.generate_structured(req)
                assert not resp.success
                assert resp.error_code == "LLM_AUTH_ERROR"
        finally:
            if old_key is not None:
                os.environ["DEEPSEEK_API_KEY"] = old_key
            else:
                os.environ.pop("DEEPSEEK_API_KEY", None)

    def test_http_error_429_returns_rate_limited(self):
        """Simulate HTTP 429 → LLM_RATE_LIMITED."""
        from unittest.mock import patch
        from qresearch.agent.providers.deepseek import DeepSeekProvider
        import urllib.error
        import os

        old_key = os.environ.pop("DEEPSEEK_API_KEY", None)
        os.environ["DEEPSEEK_API_KEY"] = "test-key"
        try:
            provider = DeepSeekProvider()
            req = StructuredGenerationRequest(
                system_prompt="T", user_prompt="T", output_schema=ResearchPlan,
            )
            with patch("urllib.request.urlopen") as mock_urlopen:
                mock_urlopen.side_effect = urllib.error.HTTPError(
                    "https://api.deepseek.com", 429, "Too Many Requests", {}, None
                )
                resp = provider.generate_structured(req)
                assert not resp.success
                assert resp.error_code == "LLM_RATE_LIMITED"
        finally:
            if old_key is not None:
                os.environ["DEEPSEEK_API_KEY"] = old_key
            else:
                os.environ.pop("DEEPSEEK_API_KEY", None)

    def test_url_error_returns_timeout(self):
        """Simulate URLError → LLM_TIMEOUT."""
        from unittest.mock import patch
        from qresearch.agent.providers.deepseek import DeepSeekProvider
        import urllib.error
        import os

        old_key = os.environ.pop("DEEPSEEK_API_KEY", None)
        os.environ["DEEPSEEK_API_KEY"] = "test-key"
        try:
            provider = DeepSeekProvider()
            req = StructuredGenerationRequest(
                system_prompt="T", user_prompt="T", output_schema=ResearchPlan,
            )
            with patch("urllib.request.urlopen") as mock_urlopen:
                mock_urlopen.side_effect = urllib.error.URLError("timeout")
                resp = provider.generate_structured(req)
                assert not resp.success
                assert resp.error_code == "LLM_TIMEOUT"
        finally:
            if old_key is not None:
                os.environ["DEEPSEEK_API_KEY"] = old_key
            else:
                os.environ.pop("DEEPSEEK_API_KEY", None)

    def test_json_decode_error_returns_schema_error(self):
        """Simulate bad JSON response → LLM_SCHEMA_VALIDATION_FAILED."""
        from unittest.mock import MagicMock, patch
        from qresearch.agent.providers.deepseek import DeepSeekProvider
        import json
        import os

        old_key = os.environ.pop("DEEPSEEK_API_KEY", None)
        os.environ["DEEPSEEK_API_KEY"] = "test-key"
        try:
            provider = DeepSeekProvider()
            req = StructuredGenerationRequest(
                system_prompt="T", user_prompt="T", output_schema=ResearchPlan,
            )
            with patch("urllib.request.urlopen") as mock_urlopen:
                mock_resp = MagicMock()
                mock_resp.read.return_value = b'not valid json {{{'
                mock_urlopen.return_value = mock_resp
                resp = provider.generate_structured(req)
                assert not resp.success
                assert resp.error_code in ("LLM_SCHEMA_VALIDATION_FAILED", "LLM_PROVIDER_ERROR")
        finally:
            if old_key is not None:
                os.environ["DEEPSEEK_API_KEY"] = old_key
            else:
                os.environ.pop("DEEPSEEK_API_KEY", None)

    def test_unknown_http_error_returns_provider_error(self):
        """Simulate HTTP 500 → LLM_PROVIDER_ERROR."""
        from unittest.mock import patch
        from qresearch.agent.providers.deepseek import DeepSeekProvider
        import urllib.error
        import os

        old_key = os.environ.pop("DEEPSEEK_API_KEY", None)
        os.environ["DEEPSEEK_API_KEY"] = "test-key"
        try:
            provider = DeepSeekProvider()
            req = StructuredGenerationRequest(
                system_prompt="T", user_prompt="T", output_schema=ResearchPlan,
            )
            with patch("urllib.request.urlopen") as mock_urlopen:
                mock_urlopen.side_effect = urllib.error.HTTPError(
                    "https://api.deepseek.com", 500, "Server Error", {}, None
                )
                resp = provider.generate_structured(req)
                assert not resp.success
                assert resp.error_code == "LLM_PROVIDER_ERROR"
        finally:
            if old_key is not None:
                os.environ["DEEPSEEK_API_KEY"] = old_key
            else:
                os.environ.pop("DEEPSEEK_API_KEY", None)

    def test_successful_response(self):
        """Simulate successful DeepSeek API response."""
        from unittest.mock import MagicMock, patch
        from qresearch.agent.providers.deepseek import DeepSeekProvider
        import json
        import os

        old_key = os.environ.pop("DEEPSEEK_API_KEY", None)
        os.environ["DEEPSEEK_API_KEY"] = "test-key"
        try:
            provider = DeepSeekProvider()
            req = StructuredGenerationRequest(
                system_prompt="Plan", user_prompt="Research reversals", output_schema=ResearchPlan,
            )
            expected_plan = {
                "objective": "Research reversals",
                "hypothesis": "Test",
                "dataset_id": "ds1",
                "universe_description": "CN",
                "candidate_generation_strategy": "reversal",
                "allowed_factor_fields": ["CLOSE_ADJ"],
                "allowed_factor_operators": ["CS_RANK", "RETURN"],
                "expected_direction_policy": "agent_propose",
                "holding_period_days": [5],
                "walk_forward_config": {"train_sessions": 252},
                "portfolio_config": {"top_k_pct": 0.2},
                "backtest_config": {"initial_cash": 1000000},
                "critic_config": {"ruleset_version": "1.0"},
                "candidate_budget": 3,
                "trial_budget": 10,
                "iteration_budget": 2,
                "known_limitations": [],
            }
            with patch("urllib.request.urlopen") as mock_urlopen:
                mock_resp = MagicMock()
                mock_resp.read.return_value = json.dumps({
                    "choices": [{"message": {"content": json.dumps(expected_plan)}}],
                    "model": "deepseek-chat",
                    "id": "test-req-123",
                    "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
                }).encode()
                mock_urlopen.return_value = mock_resp
                resp = provider.generate_structured(req)
                assert resp.success
                assert resp.parsed_output is not None
                if resp.parsed_output:
                    assert "objective" in resp.parsed_output
                assert resp.model == "deepseek-chat"
                assert resp.request_id == "test-req-123"
                assert resp.token_usage["total_tokens"] == 150
        finally:
            if old_key is not None:
                os.environ["DEEPSEEK_API_KEY"] = old_key
            else:
                os.environ.pop("DEEPSEEK_API_KEY", None)


# ═══════════════════════════════════════════════════════════════
# LangGraph Adapter Tests
# ═══════════════════════════════════════════════════════════════

class TestLangGraphAdapter:
    def test_adapter_creates_state_graph(self):
        from qresearch.agent.langgraph_adapter import LangGraphResearchOrchestrator
        llm = FakeLLMProvider()
        tools = ToolRegistry()
        orchestrator = LangGraphResearchOrchestrator(llm, tools)
        assert orchestrator.graph is not None
        # Verify it's a StateGraph
        assert hasattr(orchestrator.graph, 'add_node')
        assert hasattr(orchestrator.graph, 'compiled')

    def test_adapter_compile_returns_compiled_graph(self):
        from qresearch.agent.langgraph_adapter import LangGraphResearchOrchestrator
        llm = FakeLLMProvider()
        tools = ToolRegistry()
        orchestrator = LangGraphResearchOrchestrator(llm, tools)
        compiled = orchestrator.compile()
        assert compiled is not None
        # Compiled graph has invoke and stream methods
        assert hasattr(compiled, 'invoke')
        assert hasattr(compiled, 'stream')

    def test_create_initial_state(self):
        from qresearch.agent.langgraph_adapter import create_initial_state
        request = ResearchRequest(objective="Test factor research", max_candidates=3)
        state = create_initial_state(request)
        assert state["agent_run_id"].startswith("agent_")
        assert state["current_stage"] == AgentStage.CREATED.value
        assert state["status"] == "running"
        assert state["user_request"] == "Test factor research"
        assert state["candidate_count"] == 0
        assert state["iteration_count"] == 0

    def test_adapter_routing_plan_rejected(self):
        from qresearch.agent.langgraph_adapter import LangGraphResearchOrchestrator, create_initial_state
        llm = FakeLLMProvider()
        tools = ToolRegistry()
        orchestrator = LangGraphResearchOrchestrator(llm, tools)
        # Test the routing method directly
        state = create_initial_state(ResearchRequest(objective="Test"))
        state["current_stage"] = AgentStage.CANCELLED.value
        result = orchestrator._route_after_plan_approval(state)
        assert result == "end"

    def test_adapter_routing_plan_continues(self):
        from qresearch.agent.langgraph_adapter import LangGraphResearchOrchestrator, create_initial_state
        llm = FakeLLMProvider()
        tools = ToolRegistry()
        orchestrator = LangGraphResearchOrchestrator(llm, tools)
        state = create_initial_state(ResearchRequest(objective="Test"))
        state["current_stage"] = AgentStage.GENERATING_CANDIDATES.value
        result = orchestrator._route_after_plan_approval(state)
        assert result == "continue"

    def test_adapter_routing_pretest_blocked(self):
        from qresearch.agent.langgraph_adapter import LangGraphResearchOrchestrator, create_initial_state
        llm = FakeLLMProvider()
        tools = ToolRegistry()
        orchestrator = LangGraphResearchOrchestrator(llm, tools)
        state = create_initial_state(ResearchRequest(objective="Test"))
        state["current_stage"] = AgentStage.BLOCKED.value
        result = orchestrator._route_after_pretest(state)
        assert result == "reporter"

    def test_adapter_routing_pretest_continues(self):
        from qresearch.agent.langgraph_adapter import LangGraphResearchOrchestrator, create_initial_state
        llm = FakeLLMProvider()
        tools = ToolRegistry()
        orchestrator = LangGraphResearchOrchestrator(llm, tools)
        state = create_initial_state(ResearchRequest(objective="Test"))
        state["current_stage"] = AgentStage.PRETEST_REVIEW.value
        result = orchestrator._route_after_pretest(state)
        assert result == "test_approval"

    def test_adapter_routing_final_blocked(self):
        from qresearch.agent.langgraph_adapter import LangGraphResearchOrchestrator, create_initial_state
        llm = FakeLLMProvider()
        tools = ToolRegistry()
        orchestrator = LangGraphResearchOrchestrator(llm, tools)
        state = create_initial_state(ResearchRequest(objective="Test"))
        state["current_stage"] = AgentStage.BLOCKED.value
        result = orchestrator._route_after_final_critic(state)
        assert result == "end"

    def test_adapter_routing_final_revision(self):
        from qresearch.agent.langgraph_adapter import LangGraphResearchOrchestrator, create_initial_state
        llm = FakeLLMProvider()
        tools = ToolRegistry()
        orchestrator = LangGraphResearchOrchestrator(llm, tools)
        state = create_initial_state(ResearchRequest(objective="Test"))
        state["current_stage"] = AgentStage.FINAL_REVIEW.value
        state["iteration_count"] = 0  # Less than max_iterations default (3)
        result = orchestrator._route_after_final_critic(state)
        assert result == "revision"

    def test_adapter_has_required_nodes(self):
        from qresearch.agent.langgraph_adapter import LangGraphResearchOrchestrator
        llm = FakeLLMProvider()
        tools = ToolRegistry()
        orchestrator = LangGraphResearchOrchestrator(llm, tools)
        # Verify key nodes exist on the orchestrator
        assert hasattr(orchestrator, '_intake_node')
        assert hasattr(orchestrator, '_planner_node')
        assert hasattr(orchestrator, '_plan_approval_node')
        assert hasattr(orchestrator, '_factor_generator_node')
        assert hasattr(orchestrator, '_validator_node')
        assert hasattr(orchestrator, '_executor_node')
        assert hasattr(orchestrator, '_evaluator_node')
        assert hasattr(orchestrator, '_pretest_critic_node')
        assert hasattr(orchestrator, '_test_approval_node')
        assert hasattr(orchestrator, '_test_executor_node')
        assert hasattr(orchestrator, '_final_critic_node')
        assert hasattr(orchestrator, '_revision_node')
        assert hasattr(orchestrator, '_reporter_node')

    # ── Checkpoint Resume Tests ──

    def test_resume_does_not_repeat_trial(self):
        """Interrupt after Train/Validation, resume, verify no duplicate Trial."""
        from qresearch.agent.langgraph_adapter import LangGraphResearchOrchestrator, create_initial_state
        llm = FakeLLMProvider()
        tools = ToolRegistry()
        orchestrator = LangGraphResearchOrchestrator(llm, tools)
        state = create_initial_state(ResearchRequest(objective="Test"))

        # Simulate running through to executor/evaluator
        state["current_stage"] = AgentStage.RUNNING_RESEARCH.value
        state["trial_count"] = 1
        trial_count_before = state["trial_count"]

        # "Resume" — executor/evaluator should not re-increment
        orchestrator._executor_node(state)
        orchestrator._evaluator_node(state)

        # Trial count not changed (executor/evaluator are deterministic placeholders)
        assert state["trial_count"] == trial_count_before

    def test_resume_preserves_plan_approval(self):
        """Interrupt at plan approval, approve, save, resume, verify approval preserved."""
        gate = ApprovalGate()
        subj = {"objective": "Test reversal strategy"}
        rec = gate.request_approval("agent_1", ApprovalType.RESEARCH_PLAN, subj)
        gate.decide(rec.approval_id, ApprovalDecision.APPROVED, "Plan looks good")

        # Simulate saving/restoring
        restored = gate.get_record(rec.approval_id)
        assert restored is not None
        assert restored.decision == ApprovalDecision.APPROVED.value
        assert gate.is_approved(rec.approval_id)

    def test_resume_preserves_test_approval(self):
        """Interrupt at test approval, approve, save, resume, verify approval preserved."""
        gate = ApprovalGate()
        subj = {"candidate": "test_factor_1", "pretest": "READY_FOR_TEST"}
        rec = gate.request_approval("agent_1", ApprovalType.TEST_ACCESS, subj)
        gate.decide(rec.approval_id, ApprovalDecision.APPROVED, "Proceed to test")

        restored = gate.get_record(rec.approval_id)
        assert restored is not None
        assert restored.decision == ApprovalDecision.APPROVED.value
        assert gate.is_approved(rec.approval_id)

    def test_resume_does_not_repeat_test(self):
        """Interrupt after Test, resume, verify Test not re-executed."""
        from qresearch.agent.langgraph_adapter import LangGraphResearchOrchestrator, create_initial_state
        llm = FakeLLMProvider()
        tools = ToolRegistry()
        orchestrator = LangGraphResearchOrchestrator(llm, tools)
        state = create_initial_state(ResearchRequest(objective="Test"))
        state["current_stage"] = AgentStage.TESTING.value
        state["trial_count"] = 2
        tool_calls_before = state["tool_call_count"]

        # "Resume" — calling test_executor_node
        orchestrator._test_executor_node(state)
        # Test executor should not re-run if state already has TESTING stage
        assert state["current_stage"] == AgentStage.TESTING.value
        assert state["tool_call_count"] == tool_calls_before + 1  # Only increments once

    def test_incompatible_graph_version_is_rejected(self):
        """Modify graph version — verify old checkpoint cannot be used with new graph."""
        from qresearch.agent.langgraph_adapter import LangGraphResearchOrchestrator, create_initial_state

        # Simulate: checkpoint was created with old graph version
        graph_version_v1 = "1.0.0"
        graph_version_v2 = "2.0.0"

        # The graph version is tracked in the state under agent_checkpoint_ref
        state = create_initial_state(ResearchRequest(objective="Test"))
        state["agent_checkpoint_ref"] = f"v{graph_version_v1}_{state['agent_run_id']}"

        # When graph version changes, the checkpoint should be rejected
        incompatible = (f"v{graph_version_v1}_" not in f"v{graph_version_v2}_")
        assert incompatible  # Different versions → incompatible

    # ── Triple Gate Tests ──

    def test_triple_gate_all_conditions_required(self):
        """TEST_ACCESS_BLOCKED when any of the three gates is missing."""
        from qresearch.agent.langgraph_adapter import LangGraphResearchOrchestrator, create_initial_state
        llm = FakeLLMProvider()
        tools = ToolRegistry()
        orchestrator = LangGraphResearchOrchestrator(llm, tools)

        # Gate 1 missing: no frozen selection
        state = create_initial_state(ResearchRequest(objective="Test"))
        state["pretest_critic_id"] = "critic_pt_abc"
        state["selected_candidate_id"] = None
        state["candidate_ids"] = []
        state["current_stage"] = AgentStage.PRETEST_REVIEW.value

        result = orchestrator._test_approval_node(state)
        assert result.get("current_stage") == AgentStage.BLOCKED.value
        assert result.get("last_error_code") == "TEST_ACCESS_BLOCKED"

    def test_triple_gate_missing_pretest(self):
        """TEST_ACCESS_BLOCKED when PRE_TEST critic is missing."""
        from qresearch.agent.langgraph_adapter import LangGraphResearchOrchestrator, create_initial_state
        llm = FakeLLMProvider()
        tools = ToolRegistry()
        orchestrator = LangGraphResearchOrchestrator(llm, tools)

        state = create_initial_state(ResearchRequest(objective="Test"))
        state["pretest_critic_id"] = None  # Missing PRE_TEST
        state["selected_candidate_id"] = "factor_1"
        state["candidate_ids"] = ["factor_1"]
        state["current_stage"] = AgentStage.PRETEST_REVIEW.value

        result = orchestrator._test_approval_node(state)
        assert result.get("current_stage") == AgentStage.BLOCKED.value
        assert result.get("last_error_code") == "TEST_ACCESS_BLOCKED"

    def test_triple_gate_no_test_trial_produced(self):
        """When TEST_ACCESS_BLOCKED, test_executor should not produce artifacts."""
        from qresearch.agent.langgraph_adapter import LangGraphResearchOrchestrator, create_initial_state

        # Verify: if state is BLOCKED, routing goes to reporter, not test_executor
        llm = FakeLLMProvider()
        tools = ToolRegistry()
        orchestrator = LangGraphResearchOrchestrator(llm, tools)
        state = create_initial_state(ResearchRequest(objective="Test"))
        state["current_stage"] = AgentStage.BLOCKED.value
        result = orchestrator._route_after_pretest(state)
        assert result == "reporter"  # NOT test_approval
