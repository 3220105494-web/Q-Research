"""Duplicate detection — structural (hash) and numeric (correlation) approaches."""

import numpy as np

from qresearch.experiments.repository import ExperimentRepository


class StructuralDedup:
    """Detects structurally identical factors via hash matching."""

    def __init__(self, repo: ExperimentRepository):
        self.repo = repo

    def find_duplicates(self, factor_hash: str) -> list[str]:
        """Return experiment_ids that used the same factor_hash."""
        exps = self.repo.find_by_factor_hash(factor_hash)
        return [e.experiment_id for e in exps]

    def is_duplicate(self, factor_hash: str) -> bool:
        """Check if this factor hash has been seen before."""
        return len(self.repo.find_by_factor_hash(factor_hash)) > 1

    def unique_hash_count(self) -> int:
        """Count unique factor hashes across all experiments."""
        rows = self.repo.conn.execute(
            "SELECT COUNT(DISTINCT factor_hash) FROM experiments WHERE factor_hash != ''"
        ).fetchone()
        return rows[0] if rows else 0


class NumericDedup:
    """Detects near-duplicate factors via correlation of factor values."""

    def __init__(self, threshold: float = 0.95):
        self.threshold = threshold

    def pearson_correlation(self, values_a: np.ndarray, values_b: np.ndarray) -> float:
        """Compute Pearson correlation between two factor value arrays."""
        if len(values_a) != len(values_b):
            raise ValueError(f"Array length mismatch: {len(values_a)} vs {len(values_b)}")
        if len(values_a) < 2:
            return 0.0

        # Mask out NaN/inf values
        mask = np.isfinite(values_a) & np.isfinite(values_b)
        if mask.sum() < 2:
            return 0.0

        a = values_a[mask]
        b = values_b[mask]

        a_centered = a - a.mean()
        b_centered = b - b.mean()
        denom = np.sqrt((a_centered ** 2).sum() * (b_centered ** 2).sum())
        if denom == 0:
            return 0.0

        return float((a_centered * b_centered).sum() / denom)

    def spearman_correlation(self, values_a: np.ndarray, values_b: np.ndarray) -> float:
        """Compute Spearman rank correlation."""
        from scipy.stats import spearmanr

        mask = np.isfinite(values_a) & np.isfinite(values_b)
        if mask.sum() < 3:
            return 0.0

        corr, _ = spearmanr(values_a[mask], values_b[mask])
        return float(corr) if not np.isnan(corr) else 0.0

    def is_near_duplicate(
        self, values_a: np.ndarray, values_b: np.ndarray, method: str = "pearson"
    ) -> tuple[bool, float]:
        """Check if two factor value arrays are near-duplicates.

        Returns (is_duplicate, correlation).
        """
        if method == "spearman":
            corr = self.spearman_correlation(values_a, values_b)
        else:
            corr = self.pearson_correlation(values_a, values_b)

        return abs(corr) >= self.threshold, corr

    def find_near_duplicates(
        self, target: np.ndarray, candidates: dict[str, np.ndarray], method: str = "pearson"
    ) -> list[tuple[str, float]]:
        """Find all near-duplicate factors from a candidate pool.

        Returns list of (factor_id, correlation) sorted by |correlation| descending.
        """
        matches = []
        for fid, values in candidates.items():
            is_dup, corr = self.is_near_duplicate(target, values, method)
            if is_dup:
                matches.append((fid, corr))
        matches.sort(key=lambda x: abs(x[1]), reverse=True)
        return matches


class DedupManager:
    """Combined deduplication manager."""

    def __init__(self, repo: ExperimentRepository, numeric_threshold: float = 0.95):
        self.structural = StructuralDedup(repo)
        self.numeric = NumericDedup(threshold=numeric_threshold)

    def check_structural(self, factor_hash: str) -> list[str]:
        """Quick hash-based duplicate check."""
        return self.structural.find_duplicates(factor_hash)

    def check_numeric(self, target: np.ndarray, candidates: dict[str, np.ndarray],
                     method: str = "pearson") -> list[tuple[str, float]]:
        """Correlation-based near-duplicate check."""
        return self.numeric.find_near_duplicates(target, candidates, method)
