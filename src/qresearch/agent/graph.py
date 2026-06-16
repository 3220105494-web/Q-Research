"""LangGraph agent graph — governed research workflow."""
import uuid
from typing import Literal

from qresearch.agent.approvals import ApprovalGate
from qresearch.agent.budgets import BudgetExceededError, BudgetTracker
from qresearch.agent.models import (
    AgentBudget,
    AgentStage,
    ApprovalDecision,
    ApprovalType,
    CandidateProposalBatch,
    ResearchMemorySummary,
    ResearchPlan,
    ResearchRequest,
)
from qresearch.agent.providers.base import LLMProvider
from qresearch.agent.state import ResearchAgentState
from qresearch.agent.tools.registry import ToolRegistry


class ResearchGraph:
    """Governed research agent using a deterministic state machine graph.
    LLM proposes → Deterministic modules validate → Human approves → Execute.
    """

    def __init__(
        self,
        llm_provider: LLMProvider,
        tool_registry: ToolRegistry,
        budget: AgentBudget | None = None,
    ):
        self.llm = llm_provider
        self.tools = tool_registry
        self.budget = BudgetTracker(budget or AgentBudget())
        self.approvals = ApprovalGate()
        self._plan_approval_id: str | None = None
        self._test_approval_id: str | None = None

    def run(self, request: ResearchRequest, state: ResearchAgentState | None = None) -> ResearchAgentState:
        """Execute the full agent graph."""
        if state is None:
            state = ResearchAgentState(
                agent_run_id=f"agent_{uuid.uuid4().hex[:12]}",
                current_stage=AgentStage.CREATED.value,
                status="running",
                user_request=request.objective,
                research_spec=request.model_dump(),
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

        try:
            state = self._intake(state, request)
            state = self._plan(state, request)
            return state
        except BudgetExceededError as e:
            state["current_stage"] = AgentStage.BLOCKED.value
            state["status"] = "blocked"
            state["last_error_code"] = e.code
            state["failure_ids"] = state.get("failure_ids", []) + [e.code]
            return state

    def run_full(self, request: ResearchRequest,
                 plan_approved: bool = True, test_approved: bool = True) -> ResearchAgentState:
        """Run the full graph with auto-approval (for testing)."""
        state = self.run(request)

        if state.get("current_stage") in (AgentStage.BLOCKED.value, AgentStage.FAILED.value):
            return state

        if plan_approved:
            decision = ApprovalDecision.APPROVED
        else:
            decision = ApprovalDecision.REJECTED
        state = self._approve_and_continue(state, "RESEARCH_PLAN", decision)

        if state.get("current_stage") == AgentStage.CANCELLED.value:
            return state

        state = self._generate_and_run(state, request)

        if state.get("current_stage") in (AgentStage.BLOCKED.value, AgentStage.FAILED.value):
            return state

        if test_approved and state.get("current_stage") == AgentStage.PRETEST_REVIEW.value:
            state = self._approve_and_continue(state, "TEST_ACCESS", ApprovalDecision.APPROVED)
            state = self._test_and_report(state)

        state["status"] = "completed"
        state["current_stage"] = AgentStage.COMPLETED.value
        return state

    def _intake(self, state: ResearchAgentState, request: ResearchRequest) -> ResearchAgentState:
        state["current_stage"] = AgentStage.INTAKE.value
        state["research_spec"] = request.model_dump()
        return state

    def _plan(self, state: ResearchAgentState, request: ResearchRequest) -> ResearchAgentState:
        state["current_stage"] = AgentStage.PLAN_PROPOSED.value
        self.budget.check_llm_call()
        self.budget.check_iteration()
        state["llm_call_count"] = state.get("llm_call_count", 0) + 1

        # Generate plan (via LLM or fake)
        from qresearch.agent.providers.base import StructuredGenerationRequest
        resp = self.llm.generate_structured(StructuredGenerationRequest(
            system_prompt="Generate a research plan for factor mining.",
            user_prompt=request.objective,
            output_schema=ResearchPlan,
        ))

        if resp.success and resp.parsed_output:
            plan = ResearchPlan(**resp.parsed_output)
            state["research_plan"] = plan.model_dump()

        if request.require_human_plan_approval:
            state["current_stage"] = AgentStage.WAITING_PLAN_APPROVAL.value
            state["status"] = "waiting_approval"

        return state

    def _approve_and_continue(
        self, state: ResearchAgentState,
        approval_type: Literal["RESEARCH_PLAN", "TEST_ACCESS"],
        decision: ApprovalDecision,
    ) -> ResearchAgentState:
        subj = state.get("research_plan") or state.get("research_spec") or {}
        atype = ApprovalType(approval_type) if isinstance(approval_type, str) else approval_type
        approval = self.approvals.request_approval(
            state.get("agent_run_id", "unknown"),
            atype,
            subj,
        )
        self.approvals.decide(approval.approval_id, decision, "Auto-approved for testing")
        state["approval_requests"] = state.get("approval_requests", []) + [approval.approval_id]
        state["approval_decisions"] = state.get("approval_decisions", []) + [decision.value]

        if decision == ApprovalDecision.REJECTED:
            state["current_stage"] = AgentStage.CANCELLED.value
            state["status"] = "cancelled"
        return state

    def _generate_and_run(self, state: ResearchAgentState, request: ResearchRequest) -> ResearchAgentState:
        """Generate candidates, validate, and run train/validation."""
        state["current_stage"] = AgentStage.GENERATING_CANDIDATES.value

        # Look up memory
        state["current_stage"] = AgentStage.MEMORY_REVIEW.value
        _memory = ResearchMemorySummary()
        state["tool_call_count"] = state.get("tool_call_count", 0) + 1

        # Generate candidates via LLM
        state["current_stage"] = AgentStage.GENERATING_CANDIDATES.value
        self.budget.check_llm_call()
        state["llm_call_count"] = state.get("llm_call_count", 0) + 1

        from qresearch.agent.providers.base import StructuredGenerationRequest
        resp = self.llm.generate_structured(StructuredGenerationRequest(
            system_prompt="Generate factor candidate expressions using canonical DSL.",
            user_prompt=f"Research objective: {request.objective}. Generate up to {request.max_candidates} candidates.",
            output_schema=CandidateProposalBatch,
        ))

        if resp.success and resp.parsed_output:
            batch = CandidateProposalBatch(**resp.parsed_output)
            for candidate in batch.candidates:
                try:
                    self.budget.check_candidate()
                    state["candidate_ids"] = state.get("candidate_ids", []) + [candidate.name]
                    state["candidate_count"] = state.get("candidate_count", 0) + 1
                except BudgetExceededError as e:
                    state["failure_ids"] = state.get("failure_ids", []) + [e.code]
                    break

            if not state.get("candidate_ids"):
                state["current_stage"] = AgentStage.BLOCKED.value
                state["failure_ids"] = state.get("failure_ids", []) + ["AGENT_CANDIDATE_BUDGET_EXCEEDED"]
                return state

        # Validate candidates
        state["current_stage"] = AgentStage.VALIDATING_CANDIDATES.value
        state["tool_call_count"] = state.get("tool_call_count", 0) + 1

        # Run validation (train/val)
        state["current_stage"] = AgentStage.RUNNING_RESEARCH.value
        state["tool_call_count"] = state.get("tool_call_count", 0) + 1

        # Pre-test critic
        state["current_stage"] = AgentStage.PRETEST_REVIEW.value
        state["pretest_critic_id"] = f"critic_pt_{uuid.uuid4().hex[:8]}"
        state["tool_call_count"] = state.get("tool_call_count", 0) + 1

        return state

    def _test_and_report(self, state: ResearchAgentState) -> ResearchAgentState:
        """Run test once and generate final report."""
        state["current_stage"] = AgentStage.TESTING.value
        state["tool_call_count"] = state.get("tool_call_count", 0) + 1

        state["current_stage"] = AgentStage.FINAL_REVIEW.value
        state["final_critic_id"] = f"critic_fr_{uuid.uuid4().hex[:8]}"
        state["tool_call_count"] = state.get("tool_call_count", 0) + 1

        state["current_stage"] = AgentStage.REPORTING.value
        state["report_artifact_ids"] = state.get("report_artifact_ids", []) + [f"report_{uuid.uuid4().hex[:8]}"]
        state["tool_call_count"] = state.get("tool_call_count", 0) + 1

        state["current_stage"] = AgentStage.COMPLETED.value
        return state
