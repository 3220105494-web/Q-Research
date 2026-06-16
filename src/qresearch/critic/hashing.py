"""Stable hashing for critic evidence, config, and decisions."""
import hashlib
import json
from typing import Any


def critic_config_hash(config: dict[str, Any]) -> str:
    """Stable hash of critic configuration."""
    h = hashlib.sha256()
    items = sorted(config.items())
    for k, v in items:
        h.update(f"{k}={v}".encode())
    return h.hexdigest()[:16]


def evidence_hash(evidence_records: list[dict[str, Any]]) -> str:
    """Stable hash of sorted evidence records."""
    h = hashlib.sha256()
    sorted_records = sorted(evidence_records, key=lambda e: e.get("evidence_id", ""))
    for record in sorted_records:
        stable = {
            "evidence_id": record.get("evidence_id"),
            "source_type": record.get("source_type"),
            "source_id": record.get("source_id"),
            "scope": record.get("scope"),
            "metric_name": record.get("metric_name"),
            "value": str(record.get("value")),
            "content_hash": record.get("content_hash"),
        }
        h.update(json.dumps(stable, sort_keys=True).encode())
    return h.hexdigest()[:16]


def compute_critic_id(
    experiment_id: str,
    mode: str,
    config_hash: str,
    ruleset_version: str,
    evidence_hash_val: str,
) -> str:
    """Compute stable critic ID from deterministic inputs."""
    h = hashlib.sha256()
    components = [
        experiment_id,
        mode,
        config_hash,
        ruleset_version,
        evidence_hash_val,
    ]
    for c in components:
        h.update(c.encode())
    return f"critic_{h.hexdigest()[:12]}"


def rule_result_hash(rule_results: list[dict[str, Any]]) -> str:
    """Stable hash of rule results."""
    h = hashlib.sha256()
    sorted_results = sorted(rule_results, key=lambda r: r.get("rule_code", ""))
    for r in sorted_results:
        stable = {
            "rule_code": r.get("rule_code"),
            "status": r.get("status"),
            "severity": r.get("severity"),
        }
        h.update(json.dumps(stable, sort_keys=True).encode())
    return h.hexdigest()[:12]
