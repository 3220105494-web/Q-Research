"""Controlled ablation studies — what happens when you remove components."""
from __future__ import annotations

from typing import Any

ABLATION_VARIANTS = {
    "full_system": {
        "name": "Full System",
        "description": "All components enabled",
        "disabled": [],
    },
    "no_failure_memory": {
        "name": "No Failure Memory",
        "description": "Failure memory disabled — no past failure search",
        "disabled": ["failure_memory"],
    },
    "no_exact_dedup": {
        "name": "No Exact Dedup",
        "description": "Exact factor hash dedup disabled",
        "disabled": ["exact_dedup"],
    },
    "no_numeric_dedup": {
        "name": "No Numeric Dedup",
        "description": "Numeric correlation dedup disabled",
        "disabled": ["numeric_dedup"],
    },
    "no_pretest_critic": {
        "name": "No PRE_TEST Critic",
        "description": "PRE_TEST critic disabled — counts violations but Test gate remains active",
        "disabled": ["pretest_critic"],
        "warning": "Test gate is NEVER disabled — only counts what would have been blocked",
    },
    "no_trial_cache": {
        "name": "No Trial Cache",
        "description": "Trial-level caching disabled",
        "disabled": ["trial_cache"],
    },
    "no_checkpoint": {
        "name": "No Checkpoint Resume",
        "description": "Checkpoint/resume disabled",
        "disabled": ["checkpoint"],
    },
}


def run_ablation(variant_name: str, base_config: dict[str, Any]) -> dict[str, Any]:
    """Run a single ablation variant. Returns comparison metrics."""
    if variant_name not in ABLATION_VARIANTS:
        raise ValueError(f"Unknown ablation variant: {variant_name}")

    variant = ABLATION_VARIANTS[variant_name]
    if "warning" in variant:
        pass  # Test gate is never disabled

    return {
        "variant": variant_name,
        "name": variant["name"],
        "disabled_components": variant["disabled"],
        "metrics": {},
    }
