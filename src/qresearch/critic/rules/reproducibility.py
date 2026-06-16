"""Reproducibility rules."""
from qresearch.critic.models import RuleSeverity
from qresearch.critic.rules.base import BaseRule


class ArtifactHashesMatchRule(BaseRule):
    rule_code = "ARTIFACT_HASHES_MATCH"
    category = "reproducibility"
    severity = RuleSeverity.BLOCKING

    def evaluate(self, evidence, config):
        ev = self._find_evidence(evidence, "artifact_hashes_match")
        if ev is None:
            return self._result("INCONCLUSIVE", "No artifact hash verification evidence")
        match = bool(ev.value)
        return self._result(
            "PASS" if match else "FAIL",
            "All artifact hashes match expected values" if match else "Artifact hash MISMATCH — possible corruption",
            evidence_ids=[ev.evidence_id],
            observed_value=match,
            threshold=True,
            recommendation="Re-run experiment to regenerate corrupted artifacts" if not match else None,
        )


class GitCommitRecordedRule(BaseRule):
    rule_code = "GIT_COMMIT_RECORDED"
    category = "reproducibility"
    severity = RuleSeverity.WARNING

    def evaluate(self, evidence, config):
        ev = self._find_evidence(evidence, "git_commit")
        if ev is None:
            return self._result("FAIL", "Git commit not recorded — cannot reproduce exactly")
        commit = str(ev.value)
        recorded = len(commit) >= 7
        return self._result(
            "PASS" if recorded else "FAIL",
            f"Git commit: {commit}" if recorded else "Git commit missing or too short",
            evidence_ids=[ev.evidence_id],
            observed_value=commit,
        )
