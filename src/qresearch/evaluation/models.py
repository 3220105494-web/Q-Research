"""Domain models for factor evaluation."""
from datetime import datetime
from enum import StrEnum
from pydantic import BaseModel, Field


class LabelInvalidReason(StrEnum):
    MISSING_ENTRY_PRICE = "missing_entry_price"
    MISSING_EXIT_PRICE = "missing_exit_price"
    NON_POSITIVE_ENTRY_PRICE = "non_positive_entry_price"
    NON_POSITIVE_EXIT_PRICE = "non_positive_exit_price"
    INSUFFICIENT_FUTURE_DATA = "insufficient_future_data"


class ForwardLabelConfig(BaseModel):
    signal_time: str = "close"
    execution_lag_days: int = Field(default=1, ge=1)
    holding_period_days: int = Field(default=5, ge=1)
    entry_price_field: str = "open_raw"
    exit_price_field: str = "open_raw"
    require_positive_prices: bool = True


class FactorEvalConfig(BaseModel):
    min_assets_per_date: int = 20
    min_valid_dates: int = 60


class QuantileConfig(BaseModel):
    quantiles: int = 5
    min_assets_per_date: int = 20
    tie_method: str = "average"
    preserve_ties: bool = True


class TurnoverConfig(BaseModel):
    min_common_assets: int = 20
    calculate_rank_turnover: bool = True
    calculate_rank_autocorrelation: bool = True


class DecayConfig(BaseModel):
    holding_periods: list[int] = [1, 2, 3, 5, 10, 20]


class ICRecord(BaseModel):
    datetime: str
    n_assets: int
    pearson_ic: float | None
    rank_ic: float | None
    status: str | None = None


class ICSummary(BaseModel):
    ic_type: str  # "pearson" | "spearman"
    valid_date_count: int
    mean: float | None
    std: float | None
    icir: float | None
    positive_ratio: float | None
