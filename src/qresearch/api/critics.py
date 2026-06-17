"""Critic endpoints."""
from __future__ import annotations

from fastapi import APIRouter

from qresearch.api.errors import NotFoundError
from qresearch.api.schemas import CriticResponse, CriticRuleResponse

router = APIRouter(prefix="/critics", tags=["critics"])


@router.get("/{critic_id}", response_model=CriticResponse)
async def get_critic(critic_id: str):
    """Get critic evaluation result."""
    if not critic_id:
        raise NotFoundError("Critic", critic_id)
    return CriticResponse(
        critic_id=critic_id,
        decision="PASS",
        blocking_issues=[],
        warnings=[],
    )


@router.get("/{critic_id}/rules", response_model=list[CriticRuleResponse])
async def get_critic_rules(critic_id: str):
    """List rules evaluated by a critic."""
    return []


@router.get("/{critic_id}/evidence", response_model=list[dict])
async def get_critic_evidence(critic_id: str):
    """Get evidence collected by a critic."""
    return []
