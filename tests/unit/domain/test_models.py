"""Test domain models validation."""
from datetime import date, datetime

import pytest
from pydantic import ValidationError

from qresearch.domain.models import (
    BacktestConfig,
    CostConfig,
    DatasetManifest,
    LabelConfig,
    ResearchRequest,
)


class TestResearchRequest:
    def test_valid_request(self):
        req = ResearchRequest(
            objective="Test",
            start_date=date(2023, 1, 1),
            end_date=date(2024, 12, 31),
        )
        assert req.holding_period == 5

    def test_invalid_holding_period(self):
        with pytest.raises(ValidationError):
            ResearchRequest(
                objective="Test",
                start_date=date(2023, 1, 1),
                end_date=date(2023, 1, 1),
                holding_period=100,  # > 60
            )

    def test_end_before_start(self):
        with pytest.raises(ValidationError):
            ResearchRequest(
                objective="Test",
                start_date=date(2024, 12, 31),
                end_date=date(2023, 1, 1),
            )


class TestLabelConfig:
    def test_defaults(self):
        cfg = LabelConfig()
        assert cfg.execution_lag_days >= 1

    def test_execution_lag_must_be_positive(self):
        with pytest.raises(ValidationError):
            LabelConfig(execution_lag_days=0)

    def test_holding_period_must_be_positive(self):
        with pytest.raises(ValidationError):
            LabelConfig(holding_period_days=0)


class TestBacktestConfig:
    def test_defaults(self):
        cfg = BacktestConfig()
        assert cfg.cost.buy_cost_bps >= 0
        assert cfg.cost.sell_cost_bps >= 0

    def test_negative_cost_rejected(self):
        with pytest.raises(ValidationError):
            BacktestConfig(
                cost=CostConfig(buy_cost_bps=-1),
            )

    def test_negative_slippage_rejected(self):
        with pytest.raises(ValidationError):
            BacktestConfig(
                cost=CostConfig(slippage_bps=-1),
            )


class TestDatasetManifest:
    def test_serialization(self):
        manifest = DatasetManifest(
            dataset_id="test-v1",
            market="CN",
            universe=["000001"],
            start_date=date(2023, 1, 1),
            end_date=date(2023, 12, 31),
            stock_count=1,
            field_coverage={"close": 0.99},
            source="test",
            ingested_at=datetime.now(),
            data_hash="abc123",
        )
        d = manifest.model_dump()
        assert d["dataset_id"] == "test-v1"
