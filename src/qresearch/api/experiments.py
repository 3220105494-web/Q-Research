"""Experiment endpoints."""
from __future__ import annotations

from fastapi import APIRouter

from qresearch.api.errors import NotFoundError
from qresearch.api.schemas import ExperimentResponse, TrialResponse

router = APIRouter(prefix="/experiments", tags=["experiments"])


@router.get("/{experiment_id}", response_model=ExperimentResponse)
async def get_experiment(experiment_id: str):
    """Get experiment details."""
    # For demo: return placeholder data
    if not experiment_id:
        raise NotFoundError("Experiment", experiment_id)
    return ExperimentResponse(
        experiment_id=experiment_id,
        status="completed",
        factor_name=None,
        train_rank_ic=None,
        valid_rank_ic=None,
        test_rank_ic=None,
    )


@router.get("/{experiment_id}/trials", response_model=list[TrialResponse])
async def get_experiment_trials(experiment_id: str):
    """List trials for an experiment."""
    return []
