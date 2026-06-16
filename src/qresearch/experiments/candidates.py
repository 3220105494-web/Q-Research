"""Candidate management — organizes factor candidates for trial evaluation."""
from __future__ import annotations

import uuid
from typing import Any


class CandidateManager:
    """Manages factor candidates within an experiment."""

    def __init__(self) -> None:
        self._candidates: dict[str, list[dict[str, Any]]] = {}

    def register_candidate(self, experiment_id: str, candidate_id: str,
                           factor_hash: str, expected_direction: str = "positive",
                           metadata: dict[str, Any] | None = None) -> str:
        """Register a candidate factor for an experiment."""
        if experiment_id not in self._candidates:
            self._candidates[experiment_id] = []
        entry = {
            "candidate_id": candidate_id,
            "factor_hash": factor_hash,
            "expected_direction": expected_direction,
            "metadata": metadata or {},
        }
        self._candidates[experiment_id].append(entry)
        return candidate_id

    def get_candidates(self, experiment_id: str) -> list[dict[str, Any]]:
        return self._candidates.get(experiment_id, [])

    def select_top_n(self, experiment_id: str, n: int,
                     scores: dict[str, float], metric_higher_is_better: bool = True) -> list[str]:
        """Select top N candidates by score."""
        candidates = self.get_candidates(experiment_id)
        sentinel = float("-inf" if metric_higher_is_better else "inf")
        scored = [(c["candidate_id"], scores.get(c["candidate_id"], sentinel))
                  for c in candidates]
        reverse = metric_higher_is_better
        scored.sort(key=lambda x: x[1], reverse=reverse)
        return [cid for cid, _ in scored[:n]]

    def candidate_count(self, experiment_id: str) -> int:
        return len(self._candidates.get(experiment_id, []))


def generate_candidate_id() -> str:
    return f"cand_{uuid.uuid4().hex[:8]}"
