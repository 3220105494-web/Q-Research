"""Benchmark comparison — compare two benchmark IDs."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class BenchmarkComparison:
    left_id: str
    right_id: str
    left_metrics: dict[str, Any]
    right_metrics: dict[str, Any]
    deltas: dict[str, float]

    def summary(self) -> str:
        lines = [
            f"Benchmark Comparison: {self.left_id} vs {self.right_id}",
            "Metric | Left | Right | Delta",
        ]
        for key, delta in self.deltas.items():
            left_val = self.left_metrics.get(key, 0)
            right_val = self.right_metrics.get(key, 0)
            lines.append(f"{key} | {left_val} | {right_val} | {delta:+.4f}")
        return "\n".join(lines)
