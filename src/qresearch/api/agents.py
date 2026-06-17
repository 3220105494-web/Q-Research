"""Agent run endpoints — create, list, get, resume, cancel."""
from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends

from qresearch.agent.graph import ResearchGraph
from qresearch.agent.models import ResearchRequest
from qresearch.agent.providers.base import LLMProvider
from qresearch.agent.tools.registry import ToolRegistry
from qresearch.api.dependencies import get_budget, get_provider, get_tool_registry
from qresearch.api.errors import NotFoundError
from qresearch.api.schemas import AgentEventResponse, AgentRunResponse, ResearchRequestCreate

router = APIRouter(prefix="/agents", tags=["agents"])

# In-memory agent storage (for demo — replace with DB for production)
_agent_store: dict[str, dict] = {}


def _make_request(create: ResearchRequestCreate) -> ResearchRequest:
    hp = create.holding_period
    return ResearchRequest(
        objective=create.objective,
        market=create.market,
        max_candidates=create.max_candidates,
        max_experiments=create.max_experiments,
        max_iterations=create.max_iterations,
        holding_period_days=[hp] if isinstance(hp, int) else list(hp),
    )


@router.post("", response_model=AgentRunResponse, status_code=201)
async def create_agent(
    body: ResearchRequestCreate,
    provider: LLMProvider = Depends(get_provider),
    tools: ToolRegistry = Depends(get_tool_registry),
):
    """Create and start a new research agent run."""
    budget = get_budget()
    graph = ResearchGraph(llm_provider=provider, tool_registry=tools, budget=budget)
    request = _make_request(body)
    state = graph.run(request)

    run_id = state.get("agent_run_id", f"agent_{uuid.uuid4().hex[:12]}")
    _agent_store[run_id] = {
        "state": state,
        "graph": graph,
        "request": request,
    }

    return AgentRunResponse(
        agent_run_id=run_id,
        status=state.get("status", "running"),
        current_stage=state.get("current_stage", "CREATED"),
        candidate_count=state.get("candidate_count", 0),
        trial_count=state.get("trial_count", 0),
        research_objective=request.objective,
    )


@router.get("/{agent_run_id}", response_model=AgentRunResponse)
async def get_agent(agent_run_id: str):
    """Get agent run status."""
    entry = _agent_store.get(agent_run_id)
    if not entry:
        raise NotFoundError("AgentRun", agent_run_id)
    state = entry["state"]
    return AgentRunResponse(
        agent_run_id=agent_run_id,
        status=state.get("status", "unknown"),
        current_stage=state.get("current_stage", "unknown"),
        candidate_count=state.get("candidate_count", 0),
        trial_count=state.get("trial_count", 0),
        research_objective=state.get("user_request", ""),
    )


@router.get("/{agent_run_id}/events", response_model=AgentEventResponse)
async def get_agent_events(agent_run_id: str):
    """Get agent audit events."""
    entry = _agent_store.get(agent_run_id)
    if not entry:
        raise NotFoundError("AgentRun", agent_run_id)
    state = entry["state"]
    events = [
        {"stage": state.get("current_stage", ""), "type": "stage_transition"},
        {"type": "llm_calls", "count": state.get("llm_call_count", 0)},
        {"type": "tool_calls", "count": state.get("tool_call_count", 0)},
    ]
    return AgentEventResponse(events=events, total=len(events))


@router.post("/{agent_run_id}/resume", response_model=AgentRunResponse)
async def resume_agent(agent_run_id: str):
    """Resume an agent after approval."""
    entry = _agent_store.get(agent_run_id)
    if not entry:
        raise NotFoundError("AgentRun", agent_run_id)
    graph: ResearchGraph = entry["graph"]
    request: ResearchRequest = entry["request"]
    state = graph.run_full(request, plan_approved=True, test_approved=True)
    entry["state"] = state
    return AgentRunResponse(
        agent_run_id=agent_run_id,
        status=state.get("status", "completed"),
        current_stage=state.get("current_stage", "COMPLETED"),
        candidate_count=state.get("candidate_count", 0),
        trial_count=state.get("trial_count", 0),
        research_objective=state.get("user_request", ""),
    )


@router.post("/{agent_run_id}/cancel", response_model=AgentRunResponse)
async def cancel_agent(agent_run_id: str):
    """Cancel a running agent."""
    entry = _agent_store.get(agent_run_id)
    if not entry:
        raise NotFoundError("AgentRun", agent_run_id)
    state = entry["state"]
    state["status"] = "cancelled"
    state["current_stage"] = "CANCELLED"
    return AgentRunResponse(
        agent_run_id=agent_run_id,
        status="cancelled",
        current_stage="CANCELLED",
        candidate_count=state.get("candidate_count", 0),
        trial_count=state.get("trial_count", 0),
        research_objective=state.get("user_request", ""),
    )
