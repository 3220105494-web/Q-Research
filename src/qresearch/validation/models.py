"""Validation domain models."""
from datetime import date
from enum import StrEnum

from pydantic import BaseModel, Field


class WFMetric(StrEnum):
    DIRECTIONAL_RANK_IC = "directional_mean_rank_ic"
    RANK_ICIR = "rank_icir"
    COST_ADJUSTED_RETURN = "cost_adjusted_return"


class WFMode(StrEnum):
    EXPANDING = "expanding"
    ROLLING = "rolling"


class TestExecMode(StrEnum):
    INDEPENDENT_FOLD = "independent_fold"


class WalkForwardConfig(BaseModel):
    mode: WFMode = WFMode.EXPANDING
    train_sessions: int = Field(default=252, gt=0)
    validation_sessions: int = Field(default=63, gt=0)
    test_sessions: int = Field(default=63, gt=0)
    step_sessions: int = Field(default=63, gt=0)
    embargo_sessions: int = Field(default=0, ge=0)
    purge_overlapping_labels: bool = True
    max_candidates: int = Field(default=10, ge=1)
    max_trials: int = Field(default=10, ge=1)
    selection_metric: WFMetric = WFMetric.DIRECTIONAL_RANK_IC
    min_valid_dates: int = Field(default=30, ge=1)
    min_pair_coverage: float = Field(default=0.80, ge=0, le=1)
    test_execution_mode: TestExecMode = TestExecMode.INDEPENDENT_FOLD
    require_non_overlapping_tests: bool = True
    required_warmup_sessions: int = Field(default=20, ge=0)


class FoldRange(BaseModel):
    fold_id: int
    train_start: date; train_end: date
    validation_start: date; validation_end: date
    test_start: date; test_end: date
    train_sessions: int; validation_sessions: int; test_sessions: int


class PurgeReport(BaseModel):
    split_name: str
    original_rows: int; retained_rows: int; purged_rows: int
    earliest_signal: date | None = None
    latest_signal: date | None = None
    latest_exit: date | None = None
    reason_codes: list[str] = Field(default_factory=list)


class CandidateSpec(BaseModel):
    candidate_id: str
    factor_hash: str
    expected_direction: str
    portfolio_config_hash: str = ""
    backtest_config_hash: str = ""


class FoldResult(BaseModel):
    fold_id: int
    candidate_id: str
    factor_hash: str
    train_score: float | None = None
    validation_score: float | None = None
    test_score: float | None = None
    selected: bool = False
