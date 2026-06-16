"""Golden tests for experiments module — tracking, lineage, dedup, failure memory."""
import os
import tempfile

import numpy as np
import pytest

from qresearch.experiments.models import (
    ArtifactRef,
    ArtifactType,
    AuditAction,
    AuditEvent,
    ExperimentComparison,
    ExperimentSpec,
    ExperimentStatus,
    FailureRecord,
    FailureScope,
    LineageEdge,
    ReproductionManifest,
    ResearchProject,
    TrialRecord,
    TrialStatus,
)
from qresearch.experiments.hashing import (
    artifact_hash,
    compare_hashes,
    config_hash,
    experiment_hash,
    factor_structural_hash,
    failure_fingerprint,
    lineage_hash,
    stable_hash,
    trial_input_hash,
)
from qresearch.experiments.canonical import (
    are_expressions_equivalent,
    canonical_factor_expression,
    expression_signature,
    extract_operators,
    extract_parameters,
)
from qresearch.experiments.repository import ExperimentRepository
from qresearch.experiments.audit import AuditLogger
from qresearch.experiments.cache import TrialCache
from qresearch.experiments.candidates import CandidateManager, generate_candidate_id
from qresearch.experiments.runner import BudgetExceededError, TrialRunner
from qresearch.experiments.dedup import DedupManager, NumericDedup, StructuralDedup
from qresearch.experiments.lineage import LineageGraph
from qresearch.experiments.failures import FailureCapturer
from qresearch.experiments.memory import FailureMemory
from qresearch.experiments.comparison import ExperimentComparer
from qresearch.experiments.reproduction import ReproductionManager


# ═══════════════════════════════════════════════════════════════
# Hashing Tests
# ═══════════════════════════════════════════════════════════════

class TestHashing:
    def test_stable_hash_deterministic(self):
        a = stable_hash("hello", 42, {"key": "val"})
        b = stable_hash("hello", 42, {"key": "val"})
        assert a == b
        assert len(a) == 16

    def test_stable_hash_differs(self):
        a = stable_hash("hello", 42)
        b = stable_hash("hello", 43)
        assert a != b

    def test_experiment_hash(self):
        h = experiment_hash("test", "CS_RANK(RETURN(CLOSE,5))", {"trials": 10})
        assert len(h) == 16

    def test_trial_input_hash_determinism(self):
        a = trial_input_hash("exp1", 0, "CS_RANK(RETURN(CLOSE,5))", "data_hash", {"lr": 0.01})
        b = trial_input_hash("exp1", 0, "CS_RANK(RETURN(CLOSE,5))", "data_hash", {"lr": 0.01})
        assert a == b

    def test_trial_input_hash_differs_on_expression(self):
        a = trial_input_hash("exp1", 0, "CS_RANK(RETURN(CLOSE,5))", "data_hash", {})
        b = trial_input_hash("exp1", 0, "CS_RANK(RETURN(CLOSE,10))", "data_hash", {})
        assert a != b

    def test_factor_structural_hash(self):
        h = factor_structural_hash("CS_RANK(RETURN(CLOSE_ADJ,5))")
        assert len(h) == 16

    def test_artifact_hash(self):
        h = artifact_hash(b"hello world")
        assert len(h) == 16
        assert artifact_hash(b"hello world") == h

    def test_failure_fingerprint_deterministic(self):
        a = failure_fingerprint("ValueError", "column not found", ["line1", "line2"])
        b = failure_fingerprint("ValueError", "column not found", ["line1", "line2"])
        assert a == b

    def test_failure_fingerprint_case_insensitive(self):
        a = failure_fingerprint("ValueError", "COLUMN not found", [])
        b = failure_fingerprint("ValueError", "column not found", [])
        assert a == b  # normalized to lowercase

    def test_compare_hashes_constant_time(self):
        assert compare_hashes("abc", "abc")
        assert not compare_hashes("abc", "abd")
        assert not compare_hashes("abc", "ab")

    def test_config_hash(self):
        h = config_hash({"batch_size": 32, "lr": 0.001})
        assert len(h) == 12

    def test_lineage_hash(self):
        h = lineage_hash("parent_hash", "child_hash", "CS_RANK", {"window": 5})
        assert len(h) == 16


# ═══════════════════════════════════════════════════════════════
# Canonical Tests
# ═══════════════════════════════════════════════════════════════

class TestCanonical:
    def test_whitespace_normalization(self):
        expr = "CS_RANK(  RETURN(  CLOSE ,  5  )  )"
        canonical = canonical_factor_expression(expr)
        assert canonical == "CS_RANK(RETURN(CLOSE,5))"

    def test_number_normalization(self):
        expr = "MA(CLOSE,+5)"
        canonical = canonical_factor_expression(expr)
        assert canonical == "MA(CLOSE,5)"

    def test_equivalence_check(self):
        a = "CS_RANK(RETURN(CLOSE,5))"
        b = "CS_RANK( RETURN( CLOSE , 5 ) )"
        assert are_expressions_equivalent(a, b)

    def test_non_equivalent(self):
        a = "CS_RANK(RETURN(CLOSE,5))"
        b = "CS_RANK(RETURN(CLOSE,10))"
        assert not are_expressions_equivalent(a, b)

    def test_empty_expression(self):
        assert canonical_factor_expression("") == ""

    def test_extract_operators(self):
        ops = extract_operators("CS_RANK(NEG(RETURN(CLOSE_ADJ,5)))")
        assert "CS_RANK" in ops
        assert "NEG" in ops
        assert "RETURN" in ops

    def test_extract_parameters(self):
        params = extract_parameters("MA(CLOSE,20)")
        assert 20.0 in params

    def test_expression_signature(self):
        sig = expression_signature("CS_RANK(RETURN(CLOSE,5))")
        assert "CS_RANK" in sig
        assert "RETURN" in sig


# ═══════════════════════════════════════════════════════════════
# Repository Tests
# ═══════════════════════════════════════════════════════════════

class TestRepository:
    @pytest.fixture(autouse=True)
    def setup(self):
        self.repo = ExperimentRepository(":memory:")

    def test_save_and_get_project(self):
        p = ResearchProject(project_id="p1", name="My Project", description="Test")
        self.repo.save_project(p)
        retrieved = self.repo.get_project("p1")
        assert retrieved is not None
        assert retrieved.name == "My Project"
        assert retrieved.description == "Test"

    def test_list_projects(self):
        self.repo.save_project(ResearchProject(project_id="p1", name="A"))
        self.repo.save_project(ResearchProject(project_id="p2", name="B"))
        projects = self.repo.list_projects()
        assert len(projects) == 2

    def test_save_and_get_experiment(self):
        exp = ExperimentSpec(
            experiment_id="e1", name="Test Exp",
            factor_expression="CS_RANK(RETURN(CLOSE,5))",
            factor_hash="abc123", status=ExperimentStatus.PLANNED,
        )
        self.repo.save_experiment(exp)
        retrieved = self.repo.get_experiment("e1")
        assert retrieved is not None
        assert retrieved.name == "Test Exp"
        assert retrieved.factor_hash == "abc123"
        assert retrieved.status == ExperimentStatus.PLANNED

    def test_list_experiments_by_status(self):
        self.repo.save_experiment(ExperimentSpec(
            experiment_id="e1", name="A", factor_hash="h1", status=ExperimentStatus.COMPLETED,
        ))
        self.repo.save_experiment(ExperimentSpec(
            experiment_id="e2", name="B", factor_hash="h2", status=ExperimentStatus.PLANNED,
        ))
        completed = self.repo.list_experiments(status="completed")
        assert len(completed) == 1

    def test_find_by_factor_hash(self):
        self.repo.save_experiment(ExperimentSpec(
            experiment_id="e1", name="A", factor_hash="hash_xyz",
        ))
        self.repo.save_experiment(ExperimentSpec(
            experiment_id="e2", name="B", factor_hash="hash_xyz",
        ))
        matches = self.repo.find_by_factor_hash("hash_xyz")
        assert len(matches) == 2

    def test_save_and_list_trials(self):
        self.repo.save_experiment(ExperimentSpec(
            experiment_id="e1", name="Test", factor_hash="h1",
        ))
        t1 = TrialRecord(trial_id="t1", experiment_id="e1", trial_index=0,
                        status=TrialStatus.COMPLETED, validation_score=0.05)
        t2 = TrialRecord(trial_id="t2", experiment_id="e1", trial_index=1,
                        status=TrialStatus.FAILED, error_message="OOM")
        self.repo.save_trial(t1)
        self.repo.save_trial(t2)
        trials = self.repo.list_trials("e1")
        assert len(trials) == 2
        assert trials[0].validation_score == 0.05
        assert trials[1].error_message == "OOM"

    def test_find_trial_by_input_hash(self):
        self.repo.save_experiment(ExperimentSpec(
            experiment_id="e1", name="Test", factor_hash="h1",
        ))
        t = TrialRecord(trial_id="t1", experiment_id="e1", trial_index=0,
                       input_hash="input_abc", cache_hit=False)
        self.repo.save_trial(t)
        found = self.repo.find_trial_by_input_hash("input_abc")
        assert found is not None
        assert found.trial_id == "t1"

    def test_save_and_get_lineage(self):
        edge = LineageEdge(edge_id="edge1", parent_factor_hash="root",
                          child_factor_hash="child", operation="CS_RANK")
        self.repo.save_lineage_edge(edge)
        children = self.repo.get_children("root")
        assert len(children) == 1
        assert children[0].child_factor_hash == "child"
        parents = self.repo.get_parents("child")
        assert len(parents) == 1

    def test_save_and_find_failures(self):
        f = FailureRecord(failure_id="f1", fingerprint="fp1",
                         failure_type="ValueError", message="test error")
        self.repo.save_failure(f)
        matches = self.repo.find_similar_failures("fp1")
        assert len(matches) == 1

    def test_write_and_read_audit(self):
        event = AuditEvent(event_id="a1", entity_type="experiment",
                          entity_id="e1", action=AuditAction.CREATED)
        self.repo.write_audit(event)
        log = self.repo.get_audit_log("experiment", "e1")
        assert len(log) == 1
        assert log[0].action == AuditAction.CREATED

    def test_count_methods(self):
        assert self.repo.count_experiments() == 0
        assert self.repo.count_trials() == 0
        assert self.repo.count_failures() == 0
        self.repo.save_experiment(ExperimentSpec(
            experiment_id="e1", name="Test", factor_hash="h1",
        ))
        assert self.repo.count_experiments() == 1

    def test_file_persistence(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test.db")
            repo1 = ExperimentRepository(db_path)
            exp = ExperimentSpec(
                experiment_id="e1", name="Persistent",
                factor_hash="abc", factor_expression="RETURN(CLOSE,1)",
            )
            repo1.save_experiment(exp)
            repo1.save_trial(TrialRecord(
                trial_id="t1", experiment_id="e1", trial_index=0,
                validation_score=0.05,
            ))
            repo1.close()

            repo2 = ExperimentRepository(db_path)
            assert repo2.count_experiments() == 1
            assert repo2.count_trials() == 1
            retrieved = repo2.get_experiment("e1")
            assert retrieved is not None
            assert retrieved.name == "Persistent"
            repo2.close()


# ═══════════════════════════════════════════════════════════════
# Audit Tests
# ═══════════════════════════════════════════════════════════════

class TestAudit:
    def test_log_and_retrieve(self):
        repo = ExperimentRepository(":memory:")
        audit = AuditLogger(repo)
        event = audit.log("experiment", "e1", AuditAction.CREATED)
        assert event.entity_type == "experiment"
        history = audit.get_history("experiment", "e1")
        assert len(history) == 1

    def test_multiple_events(self):
        repo = ExperimentRepository(":memory:")
        audit = AuditLogger(repo)
        audit.log("experiment", "e1", AuditAction.CREATED)
        audit.log("experiment", "e1", AuditAction.STARTED)
        audit.log("experiment", "e1", AuditAction.COMPLETED)
        history = audit.get_history("experiment", "e1")
        assert len(history) == 3

    def test_get_recent(self):
        repo = ExperimentRepository(":memory:")
        audit = AuditLogger(repo)
        for i in range(10):
            audit.log("trial", f"t{i}", AuditAction.CREATED)
        recent = audit.get_recent(limit=5)
        assert len(recent) == 5


# ═══════════════════════════════════════════════════════════════
# Candidate Tests
# ═══════════════════════════════════════════════════════════════

class TestCandidates:
    def test_register_and_get(self):
        mgr = CandidateManager()
        mgr.register_candidate("exp1", "c1", "hash_a", expected_direction="positive")
        mgr.register_candidate("exp1", "c2", "hash_b", expected_direction="negative")
        candidates = mgr.get_candidates("exp1")
        assert len(candidates) == 2

    def test_select_top_n(self):
        mgr = CandidateManager()
        mgr.register_candidate("exp1", "c1", "hash_a")
        mgr.register_candidate("exp1", "c2", "hash_b")
        mgr.register_candidate("exp1", "c3", "hash_c")
        scores = {"c1": 0.05, "c2": 0.03, "c3": 0.08}
        top2 = mgr.select_top_n("exp1", 2, scores)
        assert top2 == ["c3", "c1"]

    def test_candidate_count(self):
        mgr = CandidateManager()
        assert mgr.candidate_count("exp1") == 0
        mgr.register_candidate("exp1", "c1", "hash_a")
        assert mgr.candidate_count("exp1") == 1

    def test_generate_candidate_id(self):
        cid = generate_candidate_id()
        assert cid.startswith("cand_")


# ═══════════════════════════════════════════════════════════════
# Cache Tests
# ═══════════════════════════════════════════════════════════════

class TestCache:
    def test_lookup_miss(self):
        repo = ExperimentRepository(":memory:")
        cache = TrialCache(repo)
        result = cache.lookup("nonexistent_hash")
        assert result is None

    def test_lookup_hit(self):
        repo = ExperimentRepository(":memory:")
        repo.save_experiment(ExperimentSpec(experiment_id="e1", name="Test", factor_hash="h1"))
        t = TrialRecord(
            trial_id="t1", experiment_id="e1", trial_index=0,
            input_hash="test_hash", validation_score=0.05, cache_hit=False,
        )
        repo.save_trial(t)
        cache = TrialCache(repo)
        result = cache.lookup("test_hash")
        assert result is not None
        assert result.validation_score == 0.05

    def test_create_cached_trial(self):
        repo = ExperimentRepository(":memory:")
        repo.save_experiment(ExperimentSpec(experiment_id="e1", name="Test", factor_hash="h1"))
        original = TrialRecord(
            trial_id="t_orig", experiment_id="e1", trial_index=0,
            input_hash="hash_orig", validation_score=0.05,
            config_snapshot={"lr": 0.01},
        )
        repo.save_trial(original)
        cache = TrialCache(repo)
        cached = cache.create_cached_trial("e2", 0, "hash_new", original)
        assert cached.status == TrialStatus.CACHED
        assert cached.cache_hit
        assert cached.cached_from_trial_id == "t_orig"
        assert cached.validation_score == 0.05


# ═══════════════════════════════════════════════════════════════
# Runner Tests
# ═══════════════════════════════════════════════════════════════

def _dummy_trial_func(config):
    return {
        "train_score": config.get("value", 0.5),
        "validation_score": config.get("value", 0.5),
        "test_score": config.get("value", 0.5) * 0.8,
        "scores": {"rank_ic": config.get("value", 0.5)},
        "artifacts": ["factor.parquet"],
    }


class TestRunner:
    @pytest.fixture(autouse=True)
    def setup(self):
        import tempfile
        self.tmpdir = tempfile.mkdtemp()
        os.makedirs(self.tmpdir, exist_ok=True)
        self.repo = ExperimentRepository(":memory:")
        self.exp = ExperimentSpec(
            experiment_id="exp1", name="Test", max_trials=5,
            factor_expression="CS_RANK(RETURN(CLOSE,5))", factor_hash="h1",
        )
        self.repo.save_experiment(self.exp)

    def test_run_single_trial(self):
        runner = TrialRunner(self.repo, artifact_dir=self.tmpdir)
        candidates = [{"candidate_id": "c1", "factor_expression": "CS_RANK(RETURN(CLOSE,5))", "value": 0.5}]
        results = runner.run_experiment(self.exp, _dummy_trial_func, candidates)
        assert len(results) == 1
        assert results[0].status == TrialStatus.COMPLETED
        assert results[0].validation_score == 0.5

    def test_budget_enforcement(self):
        runner = TrialRunner(self.repo, artifact_dir=self.tmpdir)
        candidates = [{"candidate_id": f"c{i}"} for i in range(10)]
        with pytest.raises(BudgetExceededError):
            runner.run_experiment(self.exp, _dummy_trial_func, candidates)

    def test_cache_hit(self):
        import os
        runner = TrialRunner(self.repo, artifact_dir=self.tmpdir)
        # Create dummy artifact so cache verification passes
        artifact_path = os.path.join(self.tmpdir, "factor.parquet")
        with open(artifact_path, "wb") as f:
            f.write(b"dummy factor data")
        candidates = [{"candidate_id": "c1", "value": 0.5}]
        results1 = runner.run_experiment(self.exp, _dummy_trial_func, candidates, data_hash="data1")
        assert not results1[0].cache_hit
        results2 = runner.run_experiment(self.exp, _dummy_trial_func, candidates, data_hash="data1")
        assert results2[0].cache_hit

    def test_experiment_updated_after_run(self):
        runner = TrialRunner(self.repo, artifact_dir=self.tmpdir)
        candidates = [
            {"candidate_id": "c1", "value": 0.3},
            {"candidate_id": "c2", "value": 0.7},
        ]
        runner.run_experiment(self.exp, _dummy_trial_func, candidates)
        exp = self.repo.get_experiment("exp1")
        assert exp is not None
        assert exp.status == ExperimentStatus.COMPLETED
        assert exp.best_score == 0.7
        assert exp.trial_count == 2

    def test_failed_trial(self):
        def failing_func(config):
            raise RuntimeError("test error")

        runner = TrialRunner(self.repo, artifact_dir=self.tmpdir)
        candidates = [{"candidate_id": "c1"}]
        results = runner.run_experiment(self.exp, failing_func, candidates)
        assert results[0].status == TrialStatus.FAILED
        assert results[0].error_message == "test error"
        assert results[0].error_traceback is not None


# ═══════════════════════════════════════════════════════════════
# Structural Dedup Tests
# ═══════════════════════════════════════════════════════════════

class TestStructuralDedup:
    def test_no_duplicates_initially(self):
        repo = ExperimentRepository(":memory:")
        sd = StructuralDedup(repo)
        assert sd.find_duplicates("hash_xyz") == []

    def test_finds_duplicate(self):
        repo = ExperimentRepository(":memory:")
        repo.save_experiment(ExperimentSpec(
            experiment_id="e1", name="A", factor_hash="hash_dup",
        ))
        repo.save_experiment(ExperimentSpec(
            experiment_id="e2", name="B", factor_hash="hash_dup",
        ))
        sd = StructuralDedup(repo)
        dups = sd.find_duplicates("hash_dup")
        assert len(dups) == 2
        assert sd.is_duplicate("hash_dup")

    def test_unique_hash_count(self):
        repo = ExperimentRepository(":memory:")
        sd = StructuralDedup(repo)
        assert sd.unique_hash_count() == 0
        repo.save_experiment(ExperimentSpec(
            experiment_id="e1", name="A", factor_hash="h1",
        ))
        repo.save_experiment(ExperimentSpec(
            experiment_id="e2", name="B", factor_hash="h2",
        ))
        assert sd.unique_hash_count() == 2


# ═══════════════════════════════════════════════════════════════
# Numeric Dedup Tests
# ═══════════════════════════════════════════════════════════════

class TestNumericDedup:
    def test_near_identical_arrays(self):
        nd = NumericDedup(threshold=0.95)
        a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        b = np.array([1.01, 1.99, 3.02, 3.98, 5.01])
        is_dup, corr = nd.is_near_duplicate(a, b)
        assert is_dup
        assert corr > 0.99

    def test_inverse_correlation_is_duplicate(self):
        nd = NumericDedup(threshold=0.95)
        a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        b = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
        is_dup, corr = nd.is_near_duplicate(a, b)
        assert is_dup
        assert corr == -1.0

    def test_uncorrelated_arrays(self):
        nd = NumericDedup(threshold=0.95)
        np.random.seed(42)
        a = np.random.randn(100)
        np.random.seed(43)
        b = np.random.randn(100)
        is_dup, corr = nd.is_near_duplicate(a, b)
        assert not is_dup

    def test_spearman_method(self):
        nd = NumericDedup(threshold=0.95)
        a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        b = np.array([2.0, 4.0, 6.0, 8.0, 10.0])  # perfect monotonic
        is_dup, corr = nd.is_near_duplicate(a, b, method="spearman")
        assert is_dup
        assert corr == pytest.approx(1.0)

    def test_too_few_samples(self):
        nd = NumericDedup()
        a = np.array([1.0])
        b = np.array([1.0])
        is_dup, corr = nd.is_near_duplicate(a, b)
        assert not is_dup
        assert corr == 0.0

    def test_nan_handling(self):
        nd = NumericDedup()
        a = np.array([1.0, np.nan, 3.0, 4.0, 5.0])
        b = np.array([1.0, 2.0, np.nan, 4.0, 5.0])
        is_dup, corr = nd.is_near_duplicate(a, b)
        assert is_dup  # only valid pairs are compared

    def test_find_near_duplicates(self):
        nd = NumericDedup(threshold=0.95)
        target = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        candidates = {
            "f1": np.array([1.01, 2.01, 3.01, 4.01, 5.01]),
            "f2": np.array([5.0, 4.0, 3.0, 2.0, 1.0]),
            "f3": np.array([10.0, 20.0, 30.0, 40.0, 50.0]),
        }
        matches = nd.find_near_duplicates(target, candidates)
        assert len(matches) >= 2  # f1 and f2 both match


# ═══════════════════════════════════════════════════════════════
# Dedup Manager Tests
# ═══════════════════════════════════════════════════════════════

class TestDedupManager:
    def test_combined_check(self):
        repo = ExperimentRepository(":memory:")
        repo.save_experiment(ExperimentSpec(
            experiment_id="e1", name="A", factor_hash="hash_dup",
        ))
        dm = DedupManager(repo)
        dups = dm.check_structural("hash_dup")
        assert len(dups) == 1

    def test_numeric_check(self):
        dm = DedupManager(ExperimentRepository(":memory:"))
        target = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        candidates = {"f1": np.array([1.01, 2.01, 3.01, 4.01, 5.01])}
        matches = dm.check_numeric(target, candidates)
        assert len(matches) == 1


# ═══════════════════════════════════════════════════════════════
# Lineage Tests
# ═══════════════════════════════════════════════════════════════

class TestLineage:
    @pytest.fixture(autouse=True)
    def setup(self):
        self.repo = ExperimentRepository(":memory:")
        self.graph = LineageGraph(self.repo)

    def test_add_edge(self):
        edge = self.graph.add_edge("root", "child", operation="CS_RANK")
        assert edge.parent_factor_hash == "root"
        assert edge.child_factor_hash == "child"

    def test_cycle_detection(self):
        self.graph.add_edge("a", "b")
        self.graph.add_edge("b", "c")
        with pytest.raises(ValueError, match="Cycle"):
            self.graph.add_edge("c", "a")

    def test_self_loop_detection(self):
        with pytest.raises(ValueError, match="Self-loop"):
            self.graph.add_edge("x", "x")

    def test_ancestors(self):
        self.graph.add_edge("grandparent", "parent")
        self.graph.add_edge("parent", "child")
        ancestors = self.graph.get_ancestors("child")
        assert "grandparent" in ancestors
        assert "parent" in ancestors

    def test_descendants(self):
        self.graph.add_edge("root", "child1")
        self.graph.add_edge("root", "child2")
        self.graph.add_edge("child1", "grandchild")
        descendants = self.graph.get_descendants("root")
        assert len(descendants) == 3

    def test_lineage_distance(self):
        self.graph.add_edge("a", "b")
        self.graph.add_edge("b", "c")
        assert self.graph.get_lineage_distance("a", "c") == 2
        assert self.graph.get_lineage_distance("a", "a") == 0
        assert self.graph.get_lineage_distance("c", "a") is None

    def test_root_and_leaf(self):
        self.graph.add_edge("root", "mid")
        self.graph.add_edge("mid", "leaf")
        assert self.graph.get_root_factors() == ["root"]
        assert self.graph.get_leaf_factors() == ["leaf"]

    def test_subgraph_depth_limit(self):
        self.graph.add_edge("a", "b")
        self.graph.add_edge("b", "c")
        self.graph.add_edge("c", "d")
        self.graph.add_edge("d", "e")
        sg = self.graph.get_subgraph("b", depth=1)
        assert "c" in sg["nodes"]
        assert "d" not in sg["nodes"]

    def test_validate(self):
        self.graph.add_edge("a", "b")
        result = self.graph.validate()
        assert result["valid"]
        assert result["node_count"] == 2
        assert result["edge_count"] == 1

    def test_empty_graph(self):
        result = self.graph.validate()
        assert result["valid"]
        assert result["node_count"] == 0


# ═══════════════════════════════════════════════════════════════
# Failure Capturer Tests
# ═══════════════════════════════════════════════════════════════

class TestFailureCapturer:
    @pytest.fixture(autouse=True)
    def setup(self):
        self.repo = ExperimentRepository(":memory:")
        self.capturer = FailureCapturer(self.repo)

    def test_capture_new_failure(self):
        r = self.capturer.capture("ValueError", "column not found",
                                 scope=FailureScope.TEST)
        assert r.occurrence_count == 1
        assert not r.resolved

    def test_capture_merges_on_same_fingerprint(self):
        r1 = self.capturer.capture("ValueError", "missing column close",
                                  scope=FailureScope.TEST)
        r2 = self.capturer.capture("ValueError", "missing column close",
                                  scope=FailureScope.VALIDATION)
        assert r1.failure_id == r2.failure_id
        assert r2.occurrence_count == 2

    def test_capture_different_failures(self):
        r1 = self.capturer.capture("ValueError", "missing column close")
        r2 = self.capturer.capture("TypeError", "unhashable type")
        assert r1.failure_id != r2.failure_id

    def test_resolve_failure(self):
        r = self.capturer.capture("ValueError", "test error")
        resolved = self.capturer.resolve(r.failure_id, "fixed in commit abc")
        assert resolved is not None
        assert resolved.resolved
        assert resolved.resolution_message == "fixed in commit abc"

    def test_resolve_nonexistent(self):
        result = self.capturer.resolve("nonexistent")
        assert result is None

    def test_get_active_failures(self):
        self.capturer.capture("E1", "msg1", scope=FailureScope.TEST)
        self.capturer.capture("E2", "msg2", scope=FailureScope.TEST)
        active = self.capturer.get_active_failures()
        assert len(active) == 2

    def test_failure_rate(self):
        self.capturer.capture("E1", "msg1")
        self.capturer.capture("E2", "msg2")
        rate = self.capturer.get_failure_rate()
        assert rate == 1.0  # all unresolved


# ═══════════════════════════════════════════════════════════════
# Failure Memory Tests
# ═══════════════════════════════════════════════════════════════

class TestFailureMemory:
    @pytest.fixture(autouse=True)
    def setup(self):
        self.repo = ExperimentRepository(":memory:")
        self.fm = FailureMemory(self.repo)

    def test_remember_and_recall(self):
        self.fm.remember("ValueError", "missing column", scope=FailureScope.TEST)
        fp = failure_fingerprint("ValueError", "missing column", [])
        matches = self.fm.recall(fp)
        assert len(matches) == 1

    def test_recall_by_scope(self):
        self.fm.remember("E1", "msg1", scope=FailureScope.TEST)
        self.fm.remember("E2", "msg2", scope=FailureScope.VALIDATION)
        test_failures = self.fm.recall_by_scope(FailureScope.TEST)
        assert len(test_failures) == 1

    def test_merge_similar(self):
        self.fm.remember("ValueError", "test message", scope=FailureScope.TEST)
        fp = failure_fingerprint("ValueError", "test message", [])
        self.fm.remember("ValueError", "test message", scope=FailureScope.VALIDATION)
        primary = self.fm.merge_similar(fp)
        assert primary is not None
        assert primary.occurrence_count == 2

    def test_test_isolation_issues(self):
        # Insert records directly with same fingerprint but different scopes
        # (this simulates isolation issues that the capturer's merge would hide)
        from qresearch.experiments.hashing import failure_fingerprint
        shared_fp = failure_fingerprint("E1", "same message across scopes", [])
        f1 = FailureRecord(
            failure_id="ft1", fingerprint=shared_fp,
            failure_type="E1", message="same message across scopes", scope=FailureScope.TEST,
        )
        f2 = FailureRecord(
            failure_id="fv1", fingerprint=shared_fp,
            failure_type="E1", message="same message across scopes", scope=FailureScope.VALIDATION,
        )
        self.repo.save_failure(f1)
        self.repo.save_failure(f2)

        # Also a high-frequency test failure
        f3 = FailureRecord(
            failure_id="ft3", fingerprint=failure_fingerprint("E2", "freq", []),
            failure_type="E2", message="freq", scope=FailureScope.TEST,
            occurrence_count=10,
        )
        self.repo.save_failure(f3)

        issues = self.fm.get_test_isolation_issues()
        # f1 (test, but same fingerprint appears in validation) is a cross-scope issue
        # f3 (high occurrence count) is an issue
        assert len(issues) >= 2

    def test_summarize(self):
        self.fm.remember("ValueError", "msg1", scope=FailureScope.TEST)
        self.fm.remember("TypeError", "msg2", scope=FailureScope.TEST)
        summary = self.fm.summarize()
        assert summary["total_failures"] == 2
        assert summary["unresolved"] == 2


# ═══════════════════════════════════════════════════════════════
# FailureRecord.merge_in Tests
# ═══════════════════════════════════════════════════════════════

class TestFailureMerge:
    def test_merge_increments_count(self):
        f1 = FailureRecord(
            failure_id="f1", fingerprint="fp1", failure_type="E",
            message="msg", occurrence_count=2,
        )
        f2 = FailureRecord(
            failure_id="f2", fingerprint="fp1", failure_type="E",
            message="msg", occurrence_count=3,
        )
        f1.merge_in(f2)
        assert f1.occurrence_count == 5

    def test_merge_records_merged_from(self):
        f1 = FailureRecord(
            failure_id="f1", fingerprint="fp1", failure_type="E",
            message="msg",
        )
        f2 = FailureRecord(
            failure_id="f2", fingerprint="fp1", failure_type="E",
            message="msg",
        )
        f1.merge_in(f2)
        assert "f2" in f1.merged_from

    def test_merge_updates_timestamps(self):
        f1 = FailureRecord(
            failure_id="f1", fingerprint="fp1", failure_type="E",
            message="msg", first_seen_at="2024-01-01T00:00:00",
            last_seen_at="2024-01-02T00:00:00",
        )
        f2 = FailureRecord(
            failure_id="f2", fingerprint="fp1", failure_type="E",
            message="msg", first_seen_at="2024-01-03T00:00:00",
            last_seen_at="2024-01-05T00:00:00",
        )
        f1.merge_in(f2)
        assert f1.first_seen_at == "2024-01-01T00:00:00"  # earliest
        assert f1.last_seen_at == "2024-01-05T00:00:00"  # latest


# ═══════════════════════════════════════════════════════════════
# Experiment Comparisons Tests
# ═══════════════════════════════════════════════════════════════

class TestComparison:
    def test_identical_experiments_are_compatible(self):
        repo = ExperimentRepository(":memory:")
        e1 = ExperimentSpec(
            experiment_id="e1", name="A", factor_hash="h1",
            factor_expression="CS_RANK(RETURN(CLOSE,5))",
            data_config_hash="d1",
        )
        e2 = ExperimentSpec(
            experiment_id="e2", name="A", factor_hash="h1",
            factor_expression="CS_RANK(RETURN(CLOSE,5))",
            data_config_hash="d1",
        )
        repo.save_experiment(e1)
        repo.save_experiment(e2)
        comparer = ExperimentComparer(repo)
        comp = comparer.compare("e1", "e2")
        assert comp is not None
        assert comp.compatible

    def test_different_factors_not_compatible(self):
        repo = ExperimentRepository(":memory:")
        e1 = ExperimentSpec(
            experiment_id="e1", name="A", factor_hash="h1",
            factor_expression="CS_RANK(RETURN(CLOSE,5))",
        )
        e2 = ExperimentSpec(
            experiment_id="e2", name="B", factor_hash="h2",
            factor_expression="MA(CLOSE,20)",
        )
        repo.save_experiment(e1)
        repo.save_experiment(e2)
        comparer = ExperimentComparer(repo)
        comp = comparer.compare("e1", "e2")
        assert comp is not None
        assert not comp.compatible

    def test_regression_detection(self):
        repo = ExperimentRepository(":memory:")
        e1 = ExperimentSpec(
            experiment_id="e1", name="baseline", factor_hash="h1",
            factor_expression="F", data_config_hash="d1",
            best_score=0.10,
        )
        e2 = ExperimentSpec(
            experiment_id="e2", name="candidate", factor_hash="h1",
            factor_expression="F", data_config_hash="d1",
            best_score=0.05,
        )
        repo.save_experiment(e1)
        repo.save_experiment(e2)
        comparer = ExperimentComparer(repo)
        result = comparer.detect_regression("e1", "e2")
        assert result["regression"]
        assert result["delta"] == -0.05

    def test_compare_nonexistent(self):
        repo = ExperimentRepository(":memory:")
        comparer = ExperimentComparer(repo)
        assert comparer.compare("e1", "e2") is None


# ═══════════════════════════════════════════════════════════════
# Reproduction Tests
# ═══════════════════════════════════════════════════════════════

class TestReproduction:
    def test_create_manifest(self):
        repo = ExperimentRepository(":memory:")
        exp = ExperimentSpec(
            experiment_id="e1", name="Test", factor_hash="h1",
            factor_expression="CS_RANK(RETURN(CLOSE,5))",
            best_score=0.05, trial_count=3, best_trial_id="t1",
        )
        repo.save_experiment(exp)
        trials = [
            TrialRecord(trial_id="t1", experiment_id="e1", trial_index=0,
                       artifacts=["artifact_a.parquet"]),
            TrialRecord(trial_id="t2", experiment_id="e1", trial_index=1,
                       artifacts=["artifact_b.parquet"]),
        ]
        rm = ReproductionManager(repo)
        manifest = rm.create_manifest(exp, trials, data_source="baostock")
        assert manifest.experiment_id == "e1"
        assert len(manifest.required_artifacts) == 2
        assert len(manifest.step_sequence) > 0

    def test_verify_passes(self):
        repo = ExperimentRepository(":memory:")
        exp = ExperimentSpec(
            experiment_id="e1", name="Test", factor_hash="h1",
            best_score=0.05, trial_count=3,
        )
        repo.save_experiment(exp)
        rm = ReproductionManager(repo)
        manifest = rm.create_manifest(exp, [], data_source="baostock")
        result = rm.verify(manifest.manifest_id, {"best_score": 0.05, "trial_count": 3})
        assert result["verified"]

    def test_verify_fails_on_mismatch(self):
        repo = ExperimentRepository(":memory:")
        exp = ExperimentSpec(
            experiment_id="e1", name="Test", factor_hash="h1",
            best_score=0.05, trial_count=3,
        )
        repo.save_experiment(exp)
        rm = ReproductionManager(repo)
        manifest = rm.create_manifest(exp, [], data_source="baostock")
        result = rm.verify(manifest.manifest_id, {"best_score": 0.07, "trial_count": 2})
        assert not result["verified"]
        assert len(result["issues"]) >= 1

    def test_verify_nonexistent_manifest(self):
        repo = ExperimentRepository(":memory:")
        rm = ReproductionManager(repo)
        result = rm.verify("nonexistent", {})
        assert not result["verified"]

    def test_get_manifest(self):
        repo = ExperimentRepository(":memory:")
        exp = ExperimentSpec(
            experiment_id="e1", name="Test", factor_hash="h1",
            factor_expression="F", best_score=0.05, trial_count=1,
        )
        repo.save_experiment(exp)
        rm = ReproductionManager(repo)
        manifest = rm.create_manifest(exp, [])
        retrieved = rm.get_manifest("e1")
        assert retrieved is not None
        assert retrieved.experiment_id == "e1"


# ═══════════════════════════════════════════════════════════════
# Model Tests
# ═══════════════════════════════════════════════════════════════

class TestModels:
    def test_research_project_creation(self):
        p = ResearchProject(project_id="p1", name="Test Project")
        assert p.project_id == "p1"
        assert p.experiments == []

    def test_experiment_spec_defaults(self):
        exp = ExperimentSpec(experiment_id="e1", name="Test Exp", factor_hash="h1")
        assert exp.status == ExperimentStatus.PLANNED
        assert exp.max_trials == 10
        assert exp.trial_count == 0

    def test_trial_record_scores(self):
        t = TrialRecord(
            trial_id="t1", experiment_id="e1", trial_index=0,
            train_score=0.3, validation_score=0.05, test_score=0.02,
        )
        assert t.scores == {}

    def test_lineage_edge(self):
        edge = LineageEdge(
            edge_id="e1", parent_factor_hash="root",
            child_factor_hash="child", operation="CS_RANK",
        )
        assert edge.edge_tuple() == ("root", "child")

    def test_failure_record_visible_to(self):
        f = FailureRecord(
            failure_id="f1", fingerprint="fp1", failure_type="E",
            message="msg", visible_to=["admin"],
        )
        assert "admin" in f.visible_to

    def test_audit_event(self):
        event = AuditEvent(
            event_id="a1", entity_type="experiment",
            entity_id="e1", action=AuditAction.COMPLETED,
        )
        assert event.actor == "system"

    def test_reproduction_manifest(self):
        manifest = ReproductionManifest(
            manifest_id="m1", experiment_id="e1",
            factor_expression="CS_RANK(RETURN(CLOSE,5))",
            config_snapshot={"lr": 0.01},
        )
        assert manifest.factor_expression == "CS_RANK(RETURN(CLOSE,5))"
        assert not manifest.verified
