"""Candidate selection from validation scores."""
from qresearch.validation.models import CandidateSpec, FoldResult, WFMetric


def select_best(
    candidates: list[CandidateSpec],
    validation_scores: dict[str, float],
    metric: WFMetric,
) -> tuple[CandidateSpec, float]:
    """Select the best candidate based on validation score. Deterministic tie-break."""
    scored = []
    for c in candidates:
        score = validation_scores.get(c.candidate_id, None)
        if score is not None:
            scored.append((c, score))
    if not scored:
        raise ValueError("No valid validation scores")
    # Sort by score descending, then by factor_hash for determinism
    scored.sort(key=lambda x: (-x[1], x[0].factor_hash))
    return scored[0][0], scored[0][1]
