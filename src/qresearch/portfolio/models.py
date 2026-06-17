"""Portfolio domain models."""
from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field


class StrategyType(StrEnum):
    LONG_ONLY_TOPK = "long_only_topk"


class SelectionMode(StrEnum):
    FIXED_COUNT = "fixed_count"
    PERCENTAGE = "percentage"


class TiePolicy(StrEnum):
    INCLUDE_ALL_AT_CUTOFF = "include_all_at_cutoff"
    STABLE_INSTRUMENT = "stable_instrument"


class WeightingMethod(StrEnum):
    EQUAL_WEIGHT = "equal_weight"


class CohortStatus(StrEnum):
    PLANNED = "planned"


class InitMode(StrEnum):
    RAMP_UP = "ramp_up"


class PortfolioConfig(BaseModel):
    strategy_type: StrategyType = StrategyType.LONG_ONLY_TOPK
    selection_mode: SelectionMode = SelectionMode.PERCENTAGE
    top_k: int | None = None
    top_k_pct: float | None = Field(default=0.20, gt=0, le=1.0)
    expected_direction: str = "positive"  # "positive" | "negative"

    signal_frequency_days: int = Field(default=1, ge=1)
    execution_lag_days: int = Field(default=1, ge=1)
    holding_period_days: int = Field(default=5, ge=1)

    gross_exposure_target: float = Field(default=1.0, gt=0, le=1.0)
    cohort_allocation_mode: str = "equal_fraction"
    weighting_method: WeightingMethod = WeightingMethod.EQUAL_WEIGHT

    min_assets_at_signal: int = Field(default=20, ge=1)
    tie_policy: TiePolicy = TiePolicy.INCLUDE_ALL_AT_CUTOFF
    initialization_mode: InitMode = InitMode.RAMP_UP

    @property
    def cohort_budget(self) -> float:
        return self.gross_exposure_target / self.holding_period_days


class CohortRecord(BaseModel):
    cohort_id: str
    signal_date: str
    planned_entry_date: str
    planned_exit_date: str
    status: CohortStatus = CohortStatus.PLANNED
    selected_count: int = 0
    budget_fraction: float = 0.0


class TargetWeight(BaseModel):
    plan_id: str = ""
    cohort_id: str
    instrument: str
    signal_datetime: str
    planned_entry_datetime: str
    planned_exit_datetime: str
    factor_value: float | None = None
    rank: int = 0
    target_weight: float = 0.0
    status: str = "planned"


class PlanArtifact(BaseModel):
    plan_id: str
    factor_run_id: str
    factor_hash: str
    dataset_id: str
    portfolio_config_hash: str
    signal_date_count: int = 0
    planned_cohort_count: int = 0
    skipped_signal_count: int = 0
    warnings: list[str] = Field(default_factory=list)
    status: str = "planned"
    created_at: datetime = Field(default_factory=datetime.now)
