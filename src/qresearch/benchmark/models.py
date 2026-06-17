"""Benchmark models — immutable configs after freeze."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field


class BenchmarkConfig(BaseModel):
    config_id: str
    status: Literal["DRAFT", "FROZEN", "ARCHIVED"] = "DRAFT"
    dataset_id: str
    start_date: str
    end_date: str
    universe: str = "CN"
    holding_period: int = 5
    direction: Literal["positive", "negative", "unknown"] = "unknown"
    top_k_pct: float = 0.2
    cost_bps: float = 10.0
    candidate_set: list[str] = Field(default_factory=list)
    selection_metric: str = "valid_rank_ic"
    critic_thresholds: dict[str, float] = Field(default_factory=dict)
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    frozen_at: str | None = None

    def freeze(self) -> None:
        if self.status != "DRAFT":
            raise ValueError(f"Cannot freeze config with status {self.status}")
        self.status = "FROZEN"
        self.frozen_at = datetime.now(timezone.utc).isoformat()

    def config_hash(self) -> str:
        data = self.model_dump_json(exclude={"config_id", "status", "created_at", "frozen_at"})
        return hashlib.sha256(data.encode()).hexdigest()[:16]

    def is_mutable(self) -> bool:
        return self.status == "DRAFT"


class BenchmarkResult(BaseModel):
    benchmark_id: str = Field(default_factory=lambda: f"bm_{hashlib.sha256(str(datetime.now(timezone.utc)).encode()).hexdigest()[:8]}")
    config_id: str
    config_hash: str
    baseline_results: dict[str, Any] = Field(default_factory=dict)
    agent_results: dict[str, Any] = Field(default_factory=dict)
    governance_metrics: dict[str, Any] = Field(default_factory=dict)
    ablation_results: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
