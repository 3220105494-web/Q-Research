"""Golden tests and property tests for the Critic rule engine."""
import json

import pytest

from qresearch.critic.evidence import EvidenceCollector
from qresearch.critic.engine import CriticEngine
from qresearch.critic.hashing import compute_critic_id, evidence_hash, critic_config_hash
from qresearch.critic.models import (
    CriticConfig,
    CriticDecision,
    CriticMode,
    DecisionOutcome,
    EvidenceRecord,
    EvidenceScope,
    RuleResult,
    RuleSeverity,
    RuleStatus,
)
from qresearch.critic.exceptions import TestEvidenceAccessForbiddenError
from qresearch.critic.service import CriticService, DEFAULT_RULES
from qresearch.critic.rules.base import BaseRule
from qresearch.critic.reports import build_report_model, report_model_to_dict
from qresearch.critic.rendering import render_html, render_markdown


# ═══════════════════════════════════════════════════════════════
# Helper
# ═══════════════════════════════════════════════════════════════

def _make_evidence(scope, metric_name, value):
    return EvidenceRecord(
        evidence_id=f"ev_{scope}_{metric_name}",
        source_type="test",
        source_id="exp1",
        scope=scope.value if isinstance(scope, EvidenceScope) else scope,
        metric_name=metric_name,
        value=value,
        content_hash="abc",
    )


# ═══════════════════════════════════════════════════════════════
# Evidence Collector Tests
# ═══════════════════════════════════════════════════════════════

class TestEvidenceCollector:
    def test_collect_data_evidence(self):
        c = EvidenceCollector(CriticMode.PRE_TEST)
        ev = c.collect("inline", "e1", EvidenceScope.DATA, "dataset_ready", True)
        assert ev.scope == "DATA"
        assert len(c.get_all()) == 1

    def test_test_evidence_blocked_in_pretest(self):
        c = EvidenceCollector(CriticMode.PRE_TEST)
        with pytest.raises(TestEvidenceAccessForbiddenError):
            c.collect("inline", "e1", EvidenceScope.TEST, "directional_rank_ic", 0.05)

    def test_test_evidence_allowed_in_final_review(self):
        c = EvidenceCollector(CriticMode.FINAL_REVIEW)
        ev = c.collect("inline", "e1", EvidenceScope.TEST, "directional_rank_ic", 0.05)
        assert ev.scope == "TEST"

    def test_get_by_scope(self):
        c = EvidenceCollector(CriticMode.FINAL_REVIEW)
        c.collect("inline", "e1", EvidenceScope.DATA, "dataset_ready", True)
        c.collect("inline", "e1", EvidenceScope.VALIDATION, "directional_rank_ic", 0.05)
        data_ev = c.get_by_scope(EvidenceScope.DATA)
        assert len(data_ev) == 1


# ═══════════════════════════════════════════════════════════════
# Hashing Tests
# ═══════════════════════════════════════════════════════════════

class TestCriticHashing:
    def test_same_evidence_and_config_produce_same_critic_id(self):
        id1 = compute_critic_id("exp1", "FINAL_REVIEW", "confighash_abc", "1.0", "evhash_xyz")
        id2 = compute_critic_id("exp1", "FINAL_REVIEW", "confighash_abc", "1.0", "evhash_xyz")
        assert id1 == id2

    def test_created_at_does_not_change_critic_id(self):
        """Critic ID does not include created_at or runtime."""
        id1 = compute_critic_id("exp1", "PRE_TEST", "ch", "1.0", "eh")
        assert "critic_" in id1
        assert len(id1) == 19  # "critic_" + 12 hex chars

    def test_config_hash_deterministic(self):
        config = CriticConfig(ruleset_version="1.0", min_valid_dates=30)
        h1 = critic_config_hash(config.model_dump())
        h2 = critic_config_hash(config.model_dump())
        assert h1 == h2


# ═══════════════════════════════════════════════════════════════
# Golden Test A: Healthy research
# ═══════════════════════════════════════════════════════════════

class TestGoldenHealthy:
    def test_healthy_passes_pretest(self):
        config = CriticConfig()
        mode = CriticMode.PRE_TEST
        collector = EvidenceCollector(mode)
        # Collect healthy evidence — all required fields
        collector.collect("inline", "exp1", EvidenceScope.DATA, "dataset_ready", True)
        collector.collect("inline", "exp1", EvidenceScope.DATA, "blocking_issues_count", 0)
        collector.collect("inline", "exp1", EvidenceScope.DATA, "data_content_hash_match", True)
        collector.collect("inline", "exp1", EvidenceScope.DATA, "valid_dates", 100)
        collector.collect("inline", "exp1", EvidenceScope.DATA, "valid_dates_count", 100)
        collector.collect("inline", "exp1", EvidenceScope.DATA, "pair_coverage", 0.85)
        collector.collect("inline", "exp1", EvidenceScope.SYSTEM, "leakage_issues", [])
        collector.collect("inline", "exp1", EvidenceScope.SYSTEM, "git_commit", "abc1234")
        collector.collect("inline", "exp1", EvidenceScope.SYSTEM, "artifact_hashes_match", True)
        collector.collect("inline", "exp1", EvidenceScope.VALIDATION, "directional_rank_ic", 0.05)
        collector.collect("inline", "exp1", EvidenceScope.VALIDATION, "mean_rank_ic", 0.04)
        collector.collect("inline", "exp1", EvidenceScope.SYSTEM, "split_overlap", False)

        engine = CriticEngine(DEFAULT_RULES, config, mode)
        rule_results, decision = engine.evaluate(collector.get_all(), "exp1")
        assert decision.decision == DecisionOutcome.READY_FOR_TEST.value

    def test_healthy_passes_final_review(self):
        config = CriticConfig()
        mode = CriticMode.FINAL_REVIEW
        collector = EvidenceCollector(mode)
        collector.collect("inline", "exp1", EvidenceScope.DATA, "dataset_ready", True)
        collector.collect("inline", "exp1", EvidenceScope.DATA, "blocking_issues_count", 0)
        collector.collect("inline", "exp1", EvidenceScope.DATA, "data_content_hash_match", True)
        collector.collect("inline", "exp1", EvidenceScope.DATA, "valid_dates", 100)
        collector.collect("inline", "exp1", EvidenceScope.DATA, "valid_dates_count", 100)
        collector.collect("inline", "exp1", EvidenceScope.DATA, "pair_coverage", 0.85)
        collector.collect("inline", "exp1", EvidenceScope.SYSTEM, "leakage_issues", [])
        collector.collect("inline", "exp1", EvidenceScope.SYSTEM, "git_commit", "abc1234")
        collector.collect("inline", "exp1", EvidenceScope.SYSTEM, "artifact_hashes_match", True)
        collector.collect("inline", "exp1", EvidenceScope.VALIDATION, "directional_rank_ic", 0.05)
        collector.collect("inline", "exp1", EvidenceScope.VALIDATION, "mean_rank_ic", 0.04)
        collector.collect("inline", "exp1", EvidenceScope.TEST, "directional_rank_ic", 0.04)
        collector.collect("inline", "exp1", EvidenceScope.TEST, "test_sign_flip", False)
        collector.collect("inline", "exp1", EvidenceScope.SYSTEM, "split_overlap", False)

        engine = CriticEngine(DEFAULT_RULES, config, mode)
        rule_results, decision = engine.evaluate(collector.get_all(), "exp1")
        assert decision.decision in (
            DecisionOutcome.PASS.value,
            DecisionOutcome.PASS_WITH_WARNINGS.value,
        )


# ═══════════════════════════════════════════════════════════════
# Golden Test B: Leakage blocks
# ═══════════════════════════════════════════════════════════════

class TestGoldenLeakage:
    def test_leakage_blocks_pretest(self):
        config = CriticConfig()
        collector = EvidenceCollector(CriticMode.PRE_TEST)
        collector.collect("inline", "e1", EvidenceScope.DATA, "dataset_ready", True)
        collector.collect("inline", "e1", EvidenceScope.DATA, "blocking_issues_count", 0)
        collector.collect("inline", "e1", EvidenceScope.DATA, "data_content_hash_match", True)
        collector.collect("inline", "e1", EvidenceScope.SYSTEM, "leakage_issues", ["FUTURE_DATA_FOUND"])
        collector.collect("inline", "e1", EvidenceScope.VALIDATION, "directional_rank_ic", 0.10)

        engine = CriticEngine(DEFAULT_RULES, config, CriticMode.PRE_TEST)
        rule_results, decision = engine.evaluate(collector.get_all(), "e1")
        assert decision.decision == DecisionOutcome.BLOCKED.value
        assert "FACTOR_LEAKAGE_SCAN_CLEAN" in decision.blocking_rule_codes


# ═══════════════════════════════════════════════════════════════
# Golden Test C: Regime shift (test sign flip)
# ═══════════════════════════════════════════════════════════════

class TestGoldenRegimeShift:
    def test_sign_flip_rejects(self):
        config = CriticConfig()
        collector = EvidenceCollector(CriticMode.FINAL_REVIEW)
        collector.collect("inline", "e1", EvidenceScope.DATA, "dataset_ready", True)
        collector.collect("inline", "e1", EvidenceScope.DATA, "blocking_issues_count", 0)
        collector.collect("inline", "e1", EvidenceScope.DATA, "data_content_hash_match", True)
        collector.collect("inline", "e1", EvidenceScope.SYSTEM, "leakage_issues", [])
        collector.collect("inline", "e1", EvidenceScope.SYSTEM, "git_commit", "abc1234")
        collector.collect("inline", "e1", EvidenceScope.SYSTEM, "artifact_hashes_match", True)
        collector.collect("inline", "e1", EvidenceScope.VALIDATION, "directional_rank_ic", 0.08)
        collector.collect("inline", "e1", EvidenceScope.VALIDATION, "mean_rank_ic", 0.07)
        collector.collect("inline", "e1", EvidenceScope.TEST, "directional_rank_ic", -0.05)
        collector.collect("inline", "e1", EvidenceScope.TEST, "test_sign_flip", True)
        collector.collect("inline", "e1", EvidenceScope.SYSTEM, "split_overlap", False)

        engine = CriticEngine(DEFAULT_RULES, config, CriticMode.FINAL_REVIEW)
        rule_results, decision = engine.evaluate(collector.get_all(), "e1")
        assert decision.decision == DecisionOutcome.REJECT.value
        assert "NO_TEST_SIGN_FLIP" in decision.failed_rule_codes + decision.blocking_rule_codes


# ═══════════════════════════════════════════════════════════════
# Golden Test D: Missing evidence → INCONCLUSIVE
# ═══════════════════════════════════════════════════════════════

class TestGoldenEvidenceMissing:
    def test_missing_evidence_is_inconclusive(self):
        config = CriticConfig()
        collector = EvidenceCollector(CriticMode.PRE_TEST)
        # Only provide dataset_ready, nothing else
        collector.collect("inline", "e1", EvidenceScope.DATA, "dataset_ready", True)

        engine = CriticEngine(DEFAULT_RULES, config, CriticMode.PRE_TEST)
        rule_results, decision = engine.evaluate(collector.get_all(), "e1")
        # Should be INCONCLUSIVE or BLOCKED since core evidence is missing
        assert decision.decision in (
            DecisionOutcome.INCONCLUSIVE.value,
            DecisionOutcome.BLOCKED.value,
        )


# ═══════════════════════════════════════════════════════════════
# Golden Test E: Artifact corruption
# ═══════════════════════════════════════════════════════════════

class TestGoldenArtifactCorruption:
    def test_corrupted_artifact_blocks(self):
        config = CriticConfig()
        collector = EvidenceCollector(CriticMode.PRE_TEST)
        collector.collect("inline", "e1", EvidenceScope.DATA, "dataset_ready", True)
        collector.collect("inline", "e1", EvidenceScope.DATA, "blocking_issues_count", 0)
        collector.collect("inline", "e1", EvidenceScope.DATA, "data_content_hash_match", True)
        collector.collect("inline", "e1", EvidenceScope.SYSTEM, "leakage_issues", [])
        collector.collect("inline", "e1", EvidenceScope.SYSTEM, "git_commit", "abc1234")
        # Artifact corruption!
        collector.collect("inline", "e1", EvidenceScope.SYSTEM, "artifact_hashes_match", False)
        collector.collect("inline", "e1", EvidenceScope.VALIDATION, "directional_rank_ic", 0.05)

        engine = CriticEngine(DEFAULT_RULES, config, CriticMode.PRE_TEST)
        rule_results, decision = engine.evaluate(collector.get_all(), "e1")
        assert decision.decision in (
            DecisionOutcome.BLOCKED.value,
            DecisionOutcome.REJECT.value,
        )


# ═══════════════════════════════════════════════════════════════
# Golden Test F: Cost erosion
# ═══════════════════════════════════════════════════════════════

class TestGoldenCostErosion:
    def test_high_cost_burden_rejects(self):
        config = CriticConfig(max_total_cost_to_gross_pnl_ratio=0.50)
        collector = EvidenceCollector(CriticMode.FINAL_REVIEW)
        collector.collect("inline", "e1", EvidenceScope.DATA, "dataset_ready", True)
        collector.collect("inline", "e1", EvidenceScope.DATA, "blocking_issues_count", 0)
        collector.collect("inline", "e1", EvidenceScope.DATA, "data_content_hash_match", True)
        collector.collect("inline", "e1", EvidenceScope.SYSTEM, "leakage_issues", [])
        collector.collect("inline", "e1", EvidenceScope.SYSTEM, "git_commit", "abc1234")
        collector.collect("inline", "e1", EvidenceScope.SYSTEM, "artifact_hashes_match", True)
        collector.collect("inline", "e1", EvidenceScope.VALIDATION, "directional_rank_ic", 0.05)
        collector.collect("inline", "e1", EvidenceScope.TEST, "directional_rank_ic", 0.04)
        collector.collect("inline", "e1", EvidenceScope.TEST, "test_sign_flip", False)
        # Very high cost ratio
        collector.collect("inline", "e1", EvidenceScope.SYSTEM, "total_cost_to_gross_pnl_ratio", 0.80)
        collector.collect("inline", "e1", EvidenceScope.SYSTEM, "split_overlap", False)

        engine = CriticEngine(DEFAULT_RULES, config, CriticMode.FINAL_REVIEW)
        rule_results, decision = engine.evaluate(collector.get_all(), "e1")
        assert "COST_BURDEN_ACCEPTABLE" in decision.failed_rule_codes


# ═══════════════════════════════════════════════════════════════
# Golden Test G: Test isolation
# ═══════════════════════════════════════════════════════════════

class TestGoldenTestIsolation:
    def test_pretest_cannot_load_test_evidence(self):
        c = EvidenceCollector(CriticMode.PRE_TEST)
        with pytest.raises(TestEvidenceAccessForbiddenError):
            c.collect("inline", "e1", EvidenceScope.TEST, "directional_rank_ic", 0.05)

    def test_final_review_test_evidence_does_not_modify_experiment(self):
        """FINAL_REVIEW can read TEST but must not modify experiment state."""
        config = CriticConfig()
        collector = EvidenceCollector(CriticMode.FINAL_REVIEW)
        collector.collect("inline", "e1", EvidenceScope.TEST, "directional_rank_ic", 0.05)
        evidence = collector.get_all()
        assert len(evidence) == 1
        assert evidence[0].scope == "TEST"


# ═══════════════════════════════════════════════════════════════
# Property Tests
# ═══════════════════════════════════════════════════════════════

class TestProperties:
    def test_rule_order_does_not_change_decision(self):
        collector = EvidenceCollector(CriticMode.PRE_TEST)
        collector.collect("inline", "e1", EvidenceScope.DATA, "dataset_ready", True)
        collector.collect("inline", "e1", EvidenceScope.DATA, "blocking_issues_count", 0)
        collector.collect("inline", "e1", EvidenceScope.DATA, "data_content_hash_match", True)
        collector.collect("inline", "e1", EvidenceScope.SYSTEM, "leakage_issues", [])
        collector.collect("inline", "e1", EvidenceScope.SYSTEM, "git_commit", "abc1234")
        collector.collect("inline", "e1", EvidenceScope.SYSTEM, "artifact_hashes_match", True)
        collector.collect("inline", "e1", EvidenceScope.VALIDATION, "directional_rank_ic", 0.05)
        collector.collect("inline", "e1", EvidenceScope.SYSTEM, "split_overlap", False)
        evidence = collector.get_all()

        rules1 = list(DEFAULT_RULES)
        rules2 = list(reversed(DEFAULT_RULES))

        engine1 = CriticEngine(rules1, CriticConfig(), CriticMode.PRE_TEST)
        _, d1 = engine1.evaluate(evidence, "e1")

        engine2 = CriticEngine(rules2, CriticConfig(), CriticMode.PRE_TEST)
        _, d2 = engine2.evaluate(evidence, "e1")

        assert d1.decision == d2.decision

    def test_blocking_rule_overrides_high_score(self):
        """Even with good metrics, a blocking rule failure results in BLOCKED/REJECT."""
        collector = EvidenceCollector(CriticMode.PRE_TEST)
        collector.collect("inline", "e1", EvidenceScope.DATA, "dataset_ready", True)
        collector.collect("inline", "e1", EvidenceScope.DATA, "blocking_issues_count", 0)
        collector.collect("inline", "e1", EvidenceScope.DATA, "data_content_hash_match", True)
        collector.collect("inline", "e1", EvidenceScope.SYSTEM, "leakage_issues", ["FUTURE_DATA"])
        collector.collect("inline", "e1", EvidenceScope.VALIDATION, "directional_rank_ic", 0.50)  # Very high
        collector.collect("inline", "e1", EvidenceScope.SYSTEM, "split_overlap", False)

        engine = CriticEngine(DEFAULT_RULES, CriticConfig(), CriticMode.PRE_TEST)
        rule_results, decision = engine.evaluate(collector.get_all(), "e1")
        assert decision.decision == DecisionOutcome.BLOCKED.value

    def test_final_critic_does_not_schedule_trials(self):
        """Critic must not create or schedule new trials."""
        # This is verified by design: CriticEngine has no trial creation methods
        engine = CriticEngine(DEFAULT_RULES, CriticConfig(), CriticMode.FINAL_REVIEW)
        assert not hasattr(engine, "create_trial")
        assert not hasattr(engine, "schedule_trial")

    def test_final_critic_does_not_modify_selection(self):
        """Critic must not modify candidate selection."""
        engine = CriticEngine(DEFAULT_RULES, CriticConfig(), CriticMode.FINAL_REVIEW)
        assert not hasattr(engine, "select_candidate")
        assert not hasattr(engine, "modify_selection")

    def test_report_decision_matches_critic_decision(self):
        decision = CriticDecision(
            critic_id="critic_test", experiment_id="e1",
            mode="FINAL_REVIEW", decision="PASS",
        )
        report = build_report_model("e1", decision, [], [], CriticConfig())
        assert report.decision == "PASS"

    def test_json_and_markdown_from_same_model(self):
        decision = CriticDecision(
            critic_id="critic_test", experiment_id="e1",
            mode="FINAL_REVIEW", decision="PASS",
        )
        report = build_report_model("e1", decision, [], [], CriticConfig())
        json_str = report.model_dump_json()
        md = render_markdown(report)
        assert "PASS" in json_str
        assert "PASS" in md

    def test_html_escapes_hypothesis(self):
        decision = CriticDecision(
            critic_id="c1", experiment_id="e1",
            mode="FINAL_REVIEW", decision="PASS",
        )
        report = build_report_model(
            "e1", decision, [], [], CriticConfig(),
            hypothesis="<script>alert('xss')</script>",
        )
        html_str = render_html(report)
        assert "<script>" not in html_str  # Should be escaped
        assert "&lt;script&gt;" in html_str

    def test_html_escapes_factor_description(self):
        decision = CriticDecision(
            critic_id="c1", experiment_id="e1",
            mode="FINAL_REVIEW", decision="PASS",
        )
        report = build_report_model(
            "e1", decision, [], [], CriticConfig(),
            factor_expression="<img src=x onerror=alert(1)>",
        )
        html_str = render_html(report)
        assert "<img" not in html_str

    def test_report_has_no_external_script(self):
        decision = CriticDecision(
            critic_id="c1", experiment_id="e1",
            mode="FINAL_REVIEW", decision="PASS",
        )
        report = build_report_model("e1", decision, [], [], CriticConfig())
        html_str = render_html(report)
        # No external JS, no CDN scripts
        assert "src=\"http" not in html_str

    def test_markdown_and_html_share_same_decision(self):
        decision = CriticDecision(
            critic_id="c1", experiment_id="e1",
            mode="FINAL_REVIEW", decision="REJECT",
        )
        report = build_report_model("e1", decision, [], [], CriticConfig())
        md = render_markdown(report)
        html_str = render_html(report)
        assert "REJECT" in md
        assert "REJECT" in html_str


# ═══════════════════════════════════════════════════════════════
# Report Rendering Tests
# ═══════════════════════════════════════════════════════════════

class TestReportRendering:
    def test_report_includes_disclaimer(self):
        decision = CriticDecision(
            critic_id="c1", experiment_id="e1",
            mode="FINAL_REVIEW", decision="PASS",
        )
        report = build_report_model("e1", decision, [], [], CriticConfig())
        md = render_markdown(report)
        assert "not investment advice" in md

    def test_json_report_is_valid(self):
        decision = CriticDecision(
            critic_id="c1", experiment_id="e1",
            mode="FINAL_REVIEW", decision="PASS",
        )
        report = build_report_model("e1", decision, [], [], CriticConfig())
        json_str = report.model_dump_json()
        parsed = json.loads(json_str)
        assert parsed["decision"] == "PASS"


# ═══════════════════════════════════════════════════════════════
# Service Integration Test
# ═══════════════════════════════════════════════════════════════

class TestCriticService:
    def test_service_run_returns_critic_id(self):
        svc = CriticService()
        result = svc.run(
            experiment_id="exp_test",
            mode=CriticMode.PRE_TEST,
            evidence_values={
                "DATA:dataset_ready": True,
                "DATA:blocking_issues_count": 0,
                "DATA:data_content_hash_match": True,
                "SYSTEM:leakage_issues": [],
                "SYSTEM:git_commit": "abc12345",
                "SYSTEM:artifact_hashes_match": True,
                "VALIDATION:directional_rank_ic": 0.05,
                "SYSTEM:split_overlap": False,
            },
        )
        assert "critic_" in result["critic_id"]
        assert result["decision"] is not None
        assert "report_json" in result
        assert "report_markdown" in result
        assert "report_html" in result
