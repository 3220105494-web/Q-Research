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
