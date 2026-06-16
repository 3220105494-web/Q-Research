"""Dedup tests — sign distinction, test isolation, numeric similarity."""
import numpy as np
import pytest

from qresearch.experiments.dedup import NumericDedup, StructuralDedup, DedupManager
from qresearch.experiments.models import NumericSimilarity, TestDataNotAllowedError
from qresearch.experiments.repository import ExperimentRepository


class TestNumericDedupSign:
    def test_same_sign_positive(self):
        nd = NumericDedup(threshold=0.95)
        a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        b = np.array([2.0, 4.0, 6.0, 8.0, 10.0])  # positive monotonic
        is_dup, corr = nd.is_near_duplicate(a, b)
        assert is_dup
        assert corr > 0  # same sign

    def test_inverse_sign(self):
        nd = NumericDedup(threshold=0.95)
        a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        b = np.array([-1.0, -2.0, -3.0, -4.0, -5.0])  # perfect inverse
        is_dup, corr = nd.is_near_duplicate(a, b)
        assert is_dup  # Both same-sign and inverse-sign exceed threshold
        assert corr < 0  # negative correlation

    def test_judgment_classification(self):
        """A vs B same sign, A vs C inverse sign."""
        nd = NumericDedup(threshold=0.95)
        a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        b = np.array([2.0, 4.0, 6.0, 8.0, 10.0])  # ~1.0 correlation
        c = np.array([5.0, 4.0, 3.0, 2.0, 1.0])    # ~-1.0 correlation

        _, corr_ab = nd.is_near_duplicate(a, b)
        _, corr_ac = nd.is_near_duplicate(a, c)

        # a vs b: positive correlation -> same sign
        assert corr_ab > 0
        judgment_ab = "NUMERIC_NEAR_DUPLICATE_SAME_SIGN" if corr_ab > 0 else "NUMERIC_NEAR_DUPLICATE_INVERSE_SIGN"
        assert judgment_ab == "NUMERIC_NEAR_DUPLICATE_SAME_SIGN"

        # a vs c: negative correlation -> inverse sign
        assert corr_ac < 0
        judgment_ac = "NUMERIC_NEAR_DUPLICATE_SAME_SIGN" if corr_ac > 0 else "NUMERIC_NEAR_DUPLICATE_INVERSE_SIGN"
        assert judgment_ac == "NUMERIC_NEAR_DUPLICATE_INVERSE_SIGN"

    def test_insufficient_samples_returns_no_judgment(self):
        nd = NumericDedup(threshold=0.95)
        a = np.array([1.0])
        b = np.array([1.0])
        is_dup, corr = nd.is_near_duplicate(a, b)
        assert not is_dup
        assert corr == 0.0

    def test_input_order_independence(self):
        nd = NumericDedup()
        a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        b = np.array([1.01, 2.01, 3.01, 4.01, 5.01])
        is_dup1, corr1 = nd.is_near_duplicate(a, b)
        is_dup2, corr2 = nd.is_near_duplicate(b, a)
        assert is_dup1 == is_dup2
        assert corr1 == corr2


class TestDedupPersistence:
    def test_numeric_similarity_saved_to_repository(self):
        repo = ExperimentRepository(":memory:")
        ns = NumericSimilarity(
            similarity_id="ns1", factor_hash_a="hash_a", factor_hash_b="hash_b",
            correlation=0.97, pair_count=100, pair_coverage=0.85,
            same_sign=True, judgment="NUMERIC_NEAR_DUPLICATE_SAME_SIGN",
        )
        repo.save_numeric_similarity(ns)
        results = repo.get_numeric_similarities("hash_a")
        assert len(results) >= 1
        assert results[0].same_sign
        assert results[0].judgment == "NUMERIC_NEAR_DUPLICATE_SAME_SIGN"
