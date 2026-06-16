"""Stable hashing for experiments, trials, and factors — deterministic and reproducible."""
from __future__ import annotations

import hashlib
from datetime import datetime
from typing import Any


def stable_hash(*components: Any, length: int = 16) -> str:
    """Generate a stable SHA256 hash from arbitrary components.

    Components are serialized to JSON with sorted keys for determinism.
    Returns a hex string truncated to `length` characters.
    """
    h = hashlib.sha256()
    for c in components:
        h.update(_to_bytes(c))
    return h.hexdigest()[:length]


def _to_bytes(value: Any) -> bytes:
    """Convert any value to deterministic bytes."""
    if value is None:
        return b"null"
    if isinstance(value, bool):
        return b"true" if value else b"false"
    if isinstance(value, (int, float)):
        # Use repr for float determinism
        return repr(value).encode("utf-8")
    if isinstance(value, str):
        return value.encode("utf-8")
    if isinstance(value, (list, tuple)):
        inner = b",".join(_to_bytes(v) for v in value)
        return b"[" + inner + b"]"
    if isinstance(value, dict):
        items = sorted(value.items(), key=lambda kv: kv[0])
        inner = b",".join(_to_bytes(k) + b":" + _to_bytes(v) for k, v in items)
        return b"{" + inner + b"}"
    if isinstance(value, datetime):
        return value.isoformat().encode("utf-8")
    return str(value).encode("utf-8")


def experiment_hash(name: str, factor_expression: str, config: dict[str, Any]) -> str:
    """Stable hash for an experiment specification."""
    return stable_hash(
        "experiment",
        name,
        factor_expression,
        config,
        length=16,
    )


def trial_input_hash(
    experiment_id: str,
    trial_index: int,
    factor_expression: str,
    data_hash: str,
    config_snapshot: dict[str, Any],
) -> str:
    """Stable hash for a trial's inputs — used for cache key."""
    return stable_hash(
        "trial_input",
        experiment_id,
        trial_index,
        factor_expression,
        data_hash,
        config_snapshot,
        length=16,
    )


def factor_structural_hash(expression: str) -> str:
    """Structural hash of a factor expression — used for structural dedup."""
    return stable_hash("factor_structural", expression, length=16)


def config_hash(config: dict[str, Any]) -> str:
    """Stable hash for a configuration dictionary."""
    return stable_hash("config", config, length=12)


def artifact_hash(content: bytes) -> str:
    """SHA256 hash of artifact content."""
    return hashlib.sha256(content).hexdigest()[:16]


def failure_fingerprint(failure_type: str, message: str, traceback_lines: list[str]) -> str:
    """Stable fingerprint for a failure — used to merge similar failures."""
    normalized_msg = message.strip().lower()
    # Use first 3 traceback lines for fingerprinting (most informative)
    tb_snippet = "\n".join(traceback_lines[:3]) if traceback_lines else ""
    return stable_hash("failure", failure_type, normalized_msg, tb_snippet, length=12)


def lineage_hash(parent_hash: str, child_hash: str, operation: str, parameters: dict[str, Any]) -> str:
    """Stable hash for a lineage edge."""
    return stable_hash("lineage", parent_hash, child_hash, operation, parameters, length=16)


def compare_hashes(a: str, b: str) -> bool:
    """Constant-time hash comparison."""
    if len(a) != len(b):
        return False
    result = 0
    for ca, cb in zip(a, b):
        result |= ord(ca) ^ ord(cb)
    return result == 0
