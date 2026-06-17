"""Benchmark artifact management."""
from __future__ import annotations

from pathlib import Path


def get_benchmark_dir() -> Path:
    return Path("benchmarks")


def list_benchmark_configs() -> list[str]:
    config_dir = get_benchmark_dir() / "configs"
    if not config_dir.exists():
        return []
    return [p.stem for p in config_dir.glob("*.yaml")]
