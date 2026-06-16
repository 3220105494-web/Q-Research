"""Cache semantics tests — artifact integrity, cache keys, hit/miss."""
import os
import tempfile

import pytest

from qresearch.experiments.repository import ExperimentRepository
from qresearch.experiments.cache import TrialCache, compute_full_cache_key
from qresearch.experiments.models import CacheIntegrityError, TrialRecord, TrialStatus, ExperimentSpec


class TestCacheKey:
    def test_full_cache_key_contains_all_fields(self):
        key = compute_full_cache_key(
            experiment_id="e1", candidate_id="c1", stage="TRAIN", fold_id=0,
            dataset_content_hash="dh", factor_hash="fh",
            evaluation_config_hash="eh", portfolio_config_hash="ph",
            backtest_config_hash="bh", walk_forward_config_hash="wh",
            code_version="v1", environment_hash="env",
            factor_engine_version="fv1", evaluation_engine_version="ev1",
            backtest_engine_version="bv1", validation_engine_version="vv1",
        )
        assert key["experiment_id"] == "e1"
        assert key["stage"] == "TRAIN"
        assert key["fold_id"] == 0

    def test_dataset_change_misses_cache(self):
        key1 = compute_full_cache_key("e1", "c1", "TRAIN", 0, "data_A", "fh")
        key2 = compute_full_cache_key("e1", "c1", "TRAIN", 0, "data_B", "fh")
        assert key1 != key2

    def test_cost_change_misses_cache(self):
        key1 = compute_full_cache_key("e1", "c1", "TRAIN", 0, "dh", "fh", backtest_config_hash="cost_A")
        key2 = compute_full_cache_key("e1", "c1", "TRAIN", 0, "dh", "fh", backtest_config_hash="cost_B")
        assert key1 != key2

    def test_fold_change_misses_cache(self):
        key1 = compute_full_cache_key("e1", "c1", "TRAIN", 0, "dh", "fh")
        key2 = compute_full_cache_key("e1", "c1", "TRAIN", 1, "dh", "fh")
        assert key1 != key2

    def test_stage_change_misses_cache(self):
        key_train = compute_full_cache_key("e1", "c1", "TRAIN", 0, "dh", "fh")
        key_val = compute_full_cache_key("e1", "c1", "VALIDATION", 0, "dh", "fh")
        key_test = compute_full_cache_key("e1", "c1", "TEST", 0, "dh", "fh")
        assert key_train != key_val
        assert key_val != key_test
        assert key_train != key_test

    def test_engine_version_change_misses_cache(self):
        key1 = compute_full_cache_key("e1", "c1", "TRAIN", 0, "dh", "fh", backtest_engine_version="v1")
        key2 = compute_full_cache_key("e1", "c1", "TRAIN", 0, "dh", "fh", backtest_engine_version="v2")
        assert key1 != key2

    def test_train_cache_never_satisfies_test_request(self):
        """TRAIN cache key must never match TEST cache key even with identical inputs."""
        key_train = compute_full_cache_key("e1", "c1", "TRAIN", 0, "dh", "fh")
        key_test = compute_full_cache_key("e1", "c1", "TEST", 0, "dh", "fh")
        assert key_train != key_test


class TestArtifactIntegrity:
    def test_missing_artifact_blocks_cache_hit(self):
        repo = ExperimentRepository(":memory:")
        repo.save_experiment(ExperimentSpec(experiment_id="e1", name="Test", factor_hash="h1"))
        original = TrialRecord(
            trial_id="t_orig", experiment_id="e1", trial_index=0,
            input_hash="hash_orig", validation_score=0.05,
            artifacts=["nonexistent.parquet"],
        )
        repo.save_trial(original)
        cache = TrialCache(repo, artifact_dir="/nonexistent/path")
        with pytest.raises(CacheIntegrityError):
            cache.create_cached_trial("e2", 0, "hash_new", original)

    def test_corrupted_artifact_creates_failure_record(self):
        """Zero-size artifact should be detected as corrupted."""
        repo = ExperimentRepository(":memory:")
        repo.save_experiment(ExperimentSpec(experiment_id="e1", name="Test", factor_hash="h1"))
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create zero-size artifact
            artifact_path = os.path.join(tmpdir, "empty.parquet")
            with open(artifact_path, "wb") as f:
                pass  # Zero bytes

            original = TrialRecord(
                trial_id="t_orig", experiment_id="e1", trial_index=0,
                input_hash="hash_orig", validation_score=0.05,
                artifacts=["empty.parquet"],
            )
            repo.save_trial(original)
            cache = TrialCache(repo, artifact_dir=tmpdir)
            with pytest.raises(CacheIntegrityError):
                cache.create_cached_trial("e2", 0, "hash_new", original)
