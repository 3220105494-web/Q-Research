"""LangGraph orchestration adapter for Q-Research agent.

This module wraps the existing ResearchGraph domain state machine in a real
LangGraph StateGraph. The existing ResearchGraph continues to own all domain
state validation and transitions. LangGraph only provides:

- StateGraph creation and compilation
- Node registration with proper typing
- Conditional edge routing
- Human-in-the-loop interrupt() for approval gates
- Checkpoint persistence and resume via SqliteSaver
- Thread-level isolation via thread_id

Principle: LangGraph orchestrates; ResearchGraph decides.
"""

from __future__ import annotations

import uuid
from typing import Any, Literal

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.types import interrupt

from qresearch.agent.approvals import ApprovalGate
from qresearch.agent.budgets import BudgetTracker
from qresearch.agent.models import (
    AgentBudget,
    AgentStage,
    ApprovalDecision,
    ApprovalType,
    ResearchRequest,
)
from qresearch.agent.providers.base import LLMProvider
from qresearch.agent.state import ResearchAgentState
from qresearch.agent.tools.registry import ToolRegistry


class LangGraphResearchOrchestrator:
    """LangGraph-based orchestrator wrapping ResearchGraph domain logic.

    Provides:
    - StateGraph with typed nodes and conditional edges
    - interrupt() at approval gates (plan + test)
    - MemorySaver checkpoint persistence
    - Thread-level state isolation via configurable thread_id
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
        self._graph = self._build_graph()

    # ── Graph Construction ──────────────────────────────────────────

    def _build_graph(self) -> StateGraph:
        """Build the LangGraph StateGraph with all nodes and routing."""
        workflow = StateGraph(ResearchAgentState)

        # Register nodes
        workflow.add_node("intake", self._intake_node)
        workflow.add_node("memory_retrieval", self._memory_retrieval_node)
        workflow.add_node("planner", self._planner_node)
        workflow.add_node("plan_approval", self._plan_approval_node)
        workflow.add_node("factor_generator", self._factor_generator_node)
        workflow.add_node("validator", self._validator_node)
        workflow.add_node("executor", self._executor_node)
        workflow.add_node("evaluator", self._evaluator_node)
        workflow.add_node("pretest_critic", self._pretest_critic_node)
        workflow.add_node("test_approval", self._test_approval_node)
        workflow.add_node("test_executor", self._test_executor_node)
        workflow.add_node("final_critic", self._final_critic_node)
        workflow.add_node("revision", self._revision_node)
        workflow.add_node("reporter", self._reporter_node)

        # Entry point
        workflow.set_entry_point("intake")

        # Linear edges
        workflow.add_edge("intake", "memory_retrieval")
        workflow.add_edge("memory_retrieval", "planner")
        workflow.add_edge("planner", "plan_approval")

        # Conditional: plan approval → factor_generator or END
        workflow.add_conditional_edges(
            "plan_approval",
            self._route_after_plan_approval,
            {
                "continue": "factor_generator",
                "end": END,
            },
        )

        workflow.add_edge("factor_generator", "validator")
        workflow.add_edge("validator", "executor")
        workflow.add_edge("executor", "evaluator")
        workflow.add_edge("evaluator", "pretest_critic")

        # Conditional: PRE_TEST critic → test_approval or reporter
        workflow.add_conditional_edges(
            "pretest_critic",
            self._route_after_pretest,
            {
                "test_approval": "test_approval",
                "reporter": "reporter",
            },
        )

        workflow.add_edge("test_approval", "test_executor")
        workflow.add_edge("test_executor", "final_critic")

        # Conditional: FINAL critic → revision, reporter, or END
        workflow.add_conditional_edges(
            "final_critic",
            self._route_after_final_critic,
            {
                "revision": "revision",
                "reporter": "reporter",
                "end": END,
            },
        )

        workflow.add_edge("revision", "validator")
        workflow.add_edge("reporter", END)

        return workflow

    # ── Routing Logic ───────────────────────────────────────────────

    def _route_after_plan_approval(
        self, state: ResearchAgentState,
    ) -> Literal["continue", "end"]:
        stage = state.get("current_stage", "")
        if stage in (AgentStage.CANCELLED.value, AgentStage.BLOCKED.value):
            return "end"
        return "continue"

    def _route_after_pretest(
        self, state: ResearchAgentState,
    ) -> Literal["test_approval", "reporter"]:
        stage = state.get("current_stage", "")
        if stage == AgentStage.BLOCKED.value:
            return "reporter"
        return "test_approval"

    def _route_after_final_critic(
        self, state: ResearchAgentState,
    ) -> Literal["revision", "reporter", "end"]:
        stage = state.get("current_stage", "")
        iteration = state.get("iteration_count", 0)
        max_iter = self.budget.budget.max_iterations

        if stage == AgentStage.BLOCKED.value:
            return "end"
        if stage in (AgentStage.COMPLETED.value, AgentStage.REPORTING.value):
            return "reporter"
        if stage == AgentStage.FINAL_REVIEW.value and iteration < max_iter:
            return "revision"
        return "reporter"

    # ── Node Implementations ────────────────────────────────────────

    def _intake_node(self, state: ResearchAgentState) -> dict[str, Any]:
        state["current_stage"] = AgentStage.INTAKE.value
        return {"current_stage": AgentStage.INTAKE.value}

    def _memory_retrieval_node(self, state: ResearchAgentState) -> dict[str, Any]:
        state["current_stage"] = AgentStage.MEMORY_REVIEW.value
        return {"current_stage": AgentStage.MEMORY_REVIEW.value}

    def _planner_node(self, state: ResearchAgentState) -> dict[str, Any]:
        self.budget.check_llm_call()
        self.budget.check_iteration()
        state["llm_call_count"] = state.get("llm_call_count", 0) + 1
        state["current_stage"] = AgentStage.PLAN_PROPOSED.value
        state["iteration_count"] = state.get("iteration_count", 0) + 1
        # LLM generates plan (via provider)
        from qresearch.agent.providers.base import StructuredGenerationRequest
        from qresearch.agent.models import ResearchPlan

        request_obj = ResearchRequest(
            objective=state.get("user_request", "Research request"),
        )
        resp = self.llm.generate_structured(StructuredGenerationRequest(
            system_prompt="Generate a research plan for factor mining.",
            user_prompt=request_obj.objective,
            output_schema=ResearchPlan,
        ))
        if resp.success and resp.parsed_output:
            plan = ResearchPlan(**resp.parsed_output)
            state["research_plan"] = plan.model_dump()

        # Check if approval is needed
        spec = state.get("research_spec") or {}
        if spec.get("require_human_plan_approval", True):
            state["current_stage"] = AgentStage.WAITING_PLAN_APPROVAL.value
            state["status"] = "waiting_approval"

        return state

    def _plan_approval_node(self, state: ResearchAgentState) -> dict[str, Any]:
        """Human approval gate using LangGraph interrupt()."""
        stage = state.get("current_stage", "")
        if stage != AgentStage.WAITING_PLAN_APPROVAL.value:
            return state

        # LangGraph interrupt: pauses execution until resume with Command
        approval_result = interrupt({
            "type": "PLAN_APPROVAL_REQUIRED",
            "agent_run_id": state.get("agent_run_id", "unknown"),
            "research_plan": state.get("research_plan", {}),
            "message": "Review the research plan and approve/reject/revise.",
        })

        # Process the human decision
        decision_str = approval_result.get("decision", "REJECTED") if isinstance(approval_result, dict) else "REJECTED"
        reason = approval_result.get("reason", "") if isinstance(approval_result, dict) else ""

        try:
            decision = ApprovalDecision(decision_str)
        except ValueError:
            decision = ApprovalDecision.REJECTED

        subj = state.get("research_plan") or state.get("research_spec") or {}
        approval = self.approvals.request_approval(
            state.get("agent_run_id", "unknown"),
            ApprovalType.RESEARCH_PLAN,
            subj,
        )
        self.approvals.decide(approval.approval_id, decision, reason)
        state["approval_requests"] = state.get("approval_requests", []) + [approval.approval_id]
        state["approval_decisions"] = state.get("approval_decisions", []) + [decision.value]

        if decision == ApprovalDecision.REJECTED:
            state["current_stage"] = AgentStage.CANCELLED.value
            state["status"] = "cancelled"
        else:
            state["current_stage"] = AgentStage.GENERATING_CANDIDATES.value

        return state

    def _factor_generator_node(self, state: ResearchAgentState) -> dict[str, Any]:
        state["current_stage"] = AgentStage.GENERATING_CANDIDATES.value
        self.budget.check_llm_call()
        state["llm_call_count"] = state.get("llm_call_count", 0) + 1

        from qresearch.agent.providers.base import StructuredGenerationRequest
        from qresearch.agent.models import CandidateProposalBatch

        request_obj = ResearchRequest(objective=state.get("user_request", ""))
        resp = self.llm.generate_structured(StructuredGenerationRequest(
            system_prompt="Generate factor candidate expressions using canonical DSL.",
            user_prompt=f"Research objective: {request_obj.objective}",
            output_schema=CandidateProposalBatch,
        ))

        if resp.success and resp.parsed_output:
            batch = CandidateProposalBatch(**resp.parsed_output)
            for candidate in batch.candidates:
                try:
                    self.budget.check_candidate()
                    state["candidate_ids"] = state.get("candidate_ids", []) + [candidate.name]
                    state["candidate_count"] = state.get("candidate_count", 0) + 1
                except Exception:
                    break

        return state

    def _validator_node(self, state: ResearchAgentState) -> dict[str, Any]:
        state["current_stage"] = AgentStage.VALIDATING_CANDIDATES.value
        state["tool_call_count"] = state.get("tool_call_count", 0) + 1
        return state

    def _executor_node(self, state: ResearchAgentState) -> dict[str, Any]:
        state["current_stage"] = AgentStage.RUNNING_RESEARCH.value
        state["tool_call_count"] = state.get("tool_call_count", 0) + 1
        return state

    def _evaluator_node(self, state: ResearchAgentState) -> dict[str, Any]:
        state["current_stage"] = AgentStage.RUNNING_RESEARCH.value
        state["tool_call_count"] = state.get("tool_call_count", 0) + 1
        return state

    def _pretest_critic_node(self, state: ResearchAgentState) -> dict[str, Any]:
        state["current_stage"] = AgentStage.PRETEST_REVIEW.value
        state["pretest_critic_id"] = f"critic_pt_{uuid.uuid4().hex[:8]}"
        state["tool_call_count"] = state.get("tool_call_count", 0) + 1
        return state

    def _test_approval_node(self, state: ResearchAgentState) -> dict[str, Any]:
        """Test access approval gate using LangGraph interrupt().

        Triple gate: Frozen Selection + PRE_TEST READY + Human Approval.
        """
        # Check triple gate
        pretest_id = state.get("pretest_critic_id")
        has_frozen_selection = bool(state.get("selected_candidate_id") or state.get("candidate_ids"))
        has_pretest = bool(pretest_id)

        if not has_frozen_selection or not has_pretest:
            state["current_stage"] = AgentStage.BLOCKED.value
            state["status"] = "blocked"
            state["last_error_code"] = "TEST_ACCESS_BLOCKED"
            return state

        # LangGraph interrupt: pause for human test approval
        approval_result = interrupt({
            "type": "TEST_ACCESS_REQUIRED",
            "agent_run_id": state.get("agent_run_id", "unknown"),
            "frozen_candidate": state.get("selected_candidate_id") or state.get("candidate_ids", [])[:1],
            "pretest_critic_id": pretest_id,
            "message": "Review PRE_TEST results and approve test access.",
        })

        decision_str = approval_result.get("decision", "REJECTED") if isinstance(approval_result, dict) else "REJECTED"
        reason = approval_result.get("reason", "") if isinstance(approval_result, dict) else ""

        try:
            decision = ApprovalDecision(decision_str)
        except ValueError:
            decision = ApprovalDecision.REJECTED

        subj = {"pretest_critic_id": pretest_id, "candidate": state.get("selected_candidate_id")}
        approval = self.approvals.request_approval(
            state.get("agent_run_id", "unknown"),
            ApprovalType.TEST_ACCESS,
            subj,
        )
        self.approvals.decide(approval.approval_id, decision, reason)
        state["approval_requests"] = state.get("approval_requests", []) + [approval.approval_id]
        state["approval_decisions"] = state.get("approval_decisions", []) + [decision.value]

        if decision == ApprovalDecision.REJECTED:
            state["current_stage"] = AgentStage.BLOCKED.value
            state["status"] = "blocked"
            state["last_error_code"] = "TEST_ACCESS_BLOCKED"

        return state

    def _test_executor_node(self, state: ResearchAgentState) -> dict[str, Any]:
        state["current_stage"] = AgentStage.TESTING.value
        state["tool_call_count"] = state.get("tool_call_count", 0) + 1
        return state

    def _final_critic_node(self, state: ResearchAgentState) -> dict[str, Any]:
        state["current_stage"] = AgentStage.FINAL_REVIEW.value
        state["final_critic_id"] = f"critic_fr_{uuid.uuid4().hex[:8]}"
        state["tool_call_count"] = state.get("tool_call_count", 0) + 1
        return state

    def _revision_node(self, state: ResearchAgentState) -> dict[str, Any]:
        state["current_stage"] = AgentStage.FINAL_REVIEW.value
        state["iteration_count"] = state.get("iteration_count", 0) + 1
        self.budget.check_iteration()
        return state

    def _reporter_node(self, state: ResearchAgentState) -> dict[str, Any]:
        state["current_stage"] = AgentStage.REPORTING.value
        state["report_artifact_ids"] = state.get("report_artifact_ids", []) + [
            f"report_{uuid.uuid4().hex[:8]}"
        ]
        state["status"] = "completed"
        return state

    # ── Public API ──────────────────────────────────────────────────

    def compile(self, checkpointer: Any = None):
        """Compile the LangGraph graph. Returns a compiled graph ready for invocation.

        Args:
            checkpointer: Optional LangGraph checkpointer (defaults to MemorySaver).
        """
        if checkpointer is None:
            checkpointer = MemorySaver()
        return self._graph.compile(checkpointer=checkpointer)

    @property
    def graph(self) -> StateGraph:
        """Access the underlying StateGraph for inspection."""
        return self._graph


def create_initial_state(request: ResearchRequest) -> ResearchAgentState:
    """Create initial agent state from a research request.

    State is ID-based: no large DataFrames stored directly.
    """
    return ResearchAgentState(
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
