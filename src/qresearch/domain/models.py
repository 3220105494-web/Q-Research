"""Q-Research core domain models.

All numerical fields are computed by deterministic tools, never by LLM.
"""

from datetime import date, datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, model_validator

# ═══════════════════════════════════════════════════
# Data Schema (per Q-Research spec §11.3 and user revisions)
# ═══════════════════════════════════════════════════

class Market(StrEnum):
    CN = "CN"
    US = "US"
    DEMO = "DEMO"


class Frequency(StrEnum):
    DAILY = "1d"


class DatasetManifest(BaseModel):
    """Metadata for a loaded dataset."""
    dataset_id: str
    market: Market
    universe: list[str]
    start_date: date
    end_date: date
    frequency: Frequency = Frequency.DAILY
    stock_count: int
    field_coverage: dict[str, float]
    source: str
    ingested_at: datetime
    data_hash: str


class DataQualityReport(BaseModel):
    """Output of data quality checks."""
    dataset_id: str
    passes: bool
    min_coverage: float = 0.80
    field_coverage: dict[str, float]
    duplicate_rows: int
    negative_volume_count: int
    extreme_return_count: int
    missing_date_count: int
    delisted_in_period: list[str]
    issues: list[str]
    warnings: list[str]


class PriceFields(BaseModel):
    """Per the user spec: distinguish raw, adjusted, and execution prices."""
    open_raw: str = "open_raw"
    high_raw: str = "high_raw"
    low_raw: str = "low_raw"
    close_raw: str = "close_raw"
    open_adj: str = "open_adj"
    high_adj: str = "high_adj"
    low_adj: str = "low_adj"
    close_adj: str = "close_adj"
    preclose: str = "preclose"
    adj_factor: str = "adj_factor"
    volume: str = "volume"
    amount: str = "amount"
    tradestatus: str = "tradestatus"
    is_st: str = "is_st"
    available_at: str = "available_at"


# ═══════════════════════════════════════════════════
# Research Request & Plan
# ═══════════════════════════════════════════════════

class ResearchRequest(BaseModel):
    objective: str
    market: Market = Market.DEMO
    universe: str | list[str] = "demo"
    start_date: date
    end_date: date
    frequency: Frequency = Frequency.DAILY
    holding_period: int = Field(default=5, ge=1, le=60)
    execution_lag: int = Field(default=1, ge=1, description="Days from signal to execution")
    transaction_cost_bps: float = Field(default=10, ge=0)
    max_experiments: int = Field(default=6, ge=1, le=30)
    max_iterations: int = Field(default=3, ge=1, le=10)
    constraints: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_dates(self) -> "ResearchRequest":
        if self.start_date >= self.end_date:
            raise ValueError("start_date must be before end_date")
        return self


class FactorSpec(BaseModel):
    factor_id: str
    name: str
    hypothesis: str
    economic_rationale: str = ""
    formula_dsl: str
    required_fields: list[str]
    expected_direction: Literal["positive", "negative", "unknown"] = "unknown"
    parent_factor_ids: list[str] = Field(default_factory=list)


# ═══════════════════════════════════════════════════
# Configurations
# ═══════════════════════════════════════════════════

class CostConfig(BaseModel):
    """Transaction cost configuration."""
    buy_cost_bps: float = Field(default=5.0, ge=0)
    sell_cost_bps: float = Field(default=5.0, ge=0)
    slippage_bps: float = Field(default=5.0, ge=0)
    minimum_commission: float = Field(default=0.0, ge=0)


class PortfolioConfig(BaseModel):
    """Portfolio construction configuration."""
    mode: Literal["overlapping_cohorts"] = "overlapping_cohorts"
    signal_frequency_days: int = Field(default=1, ge=1)
    holding_period_days: int = Field(default=5, ge=1)
    cohort_weight: float = Field(default=0.2, gt=0)
    strategy_type: Literal["long_only_topk", "long_short"] = "long_only_topk"


class SelectionConfig(BaseModel):
    """Stock selection configuration."""
    top_k_pct: float = Field(default=0.2, gt=0, le=1.0)
    calculate_long_short_spread: bool = True
    bottom_k_pct: float = Field(default=0.2, gt=0, le=1.0)
    long_short_is_executable_strategy: bool = False


class TradabilityConfig(BaseModel):
    """Tradability filter configuration."""
    require_trade_status_normal: bool = True
    require_positive_volume: bool = True
    min_amount: float | None = None
    min_volume: float | None = None
    exclude_st: bool = True


class LabelConfig(BaseModel):
    """How forward returns are computed for IC and strategy evaluation."""
    signal_time: Literal["close"] = "close"
    execution_lag_days: int = Field(default=1, ge=1)
    entry_price: Literal["open_raw"] = "open_raw"
    exit_price: Literal["open_raw"] = "open_raw"
    holding_period_days: int = Field(default=5, ge=1)
    min_valid_assets_per_day: int = Field(default=10, ge=1)


# ═══════════════════════════════════════════════════
# Experiment
# ═══════════════════════════════════════════════════

class DateRange(BaseModel):
    start: date
    end: date


class BacktestConfig(BaseModel):
    portfolio: PortfolioConfig = PortfolioConfig()
    selection: SelectionConfig = SelectionConfig()
    label: LabelConfig = LabelConfig()
    cost: CostConfig = CostConfig()
    tradability: TradabilityConfig = TradabilityConfig()


class ExperimentSpec(BaseModel):
    experiment_id: str
    factor_id: str
    dataset_id: str
    train_range: DateRange
    valid_range: DateRange | None = None
    test_range: DateRange
    backtest_config: BacktestConfig
    label_config: LabelConfig
    random_seed: int | None = None


class ExperimentResult(BaseModel):
    experiment_id: str
    status: Literal["success", "failed", "rejected"]
    factor_metrics: dict[str, float | None]
    strategy_metrics: dict[str, float | None]
    risk_flags: list[str]
    artifact_paths: list[str]
    runtime_seconds: float
    factor_hash: str
    dataset_hash: str
    config_hash: str
    code_hash: str
    environment_hash: str


# ═══════════════════════════════════════════════════
# Critic
# ═══════════════════════════════════════════════════

class CriticDecision(StrEnum):
    PASS = "PASS"
    REVISE = "REVISE"
    REJECT = "REJECT"


class BlockingIssue(BaseModel):
    code: str
    message: str
    evidence: dict[str, float]


class CritiqueResult(BaseModel):
    decision: CriticDecision
    score: float = Field(ge=0, le=100)
    blocking_issues: list[BlockingIssue] = Field(default_factory=list)
    warnings: list[BlockingIssue] = Field(default_factory=list)
    revision_actions: list[str] = Field(default_factory=list)


# ═══════════════════════════════════════════════════
# State
# ═══════════════════════════════════════════════════

class QuantResearchState(BaseModel):
    project_id: str
    thread_id: str
    request: ResearchRequest
    approval_status: str = "pending"
    candidate_factors: list[FactorSpec] = Field(default_factory=list)
    experiment_specs: list[ExperimentSpec] = Field(default_factory=list)
    experiment_results: list[ExperimentResult] = Field(default_factory=list)
    critique: CritiqueResult | None = None
    iteration: int = 0
    max_iterations: int = 3
    errors: list[str] = Field(default_factory=list)
