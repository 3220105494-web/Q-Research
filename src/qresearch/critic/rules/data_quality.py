"""Data quality rules."""
from qresearch.critic.models import RuleSeverity
from qresearch.critic.rules.base import BaseRule


class DatasetReadyRule(BaseRule):
    rule_code = "DATASET_READY"
    category = "data_quality"
    severity = RuleSeverity.BLOCKING

    def evaluate(self, evidence, config):
        ev = self._find_evidence(evidence, "dataset_ready")
        if ev is None:
            return self._result("INCONCLUSIVE", "No dataset readiness evidence found")
        ready = bool(ev.value)
        return self._result(
            "PASS" if ready else "FAIL",
            "Dataset is ready" if ready else "Dataset is NOT ready",
            evidence_ids=[ev.evidence_id] if ev else [],
            observed_value=ready,
            threshold=True,
        )


class DataBlockingIssuesZeroRule(BaseRule):
    rule_code = "DATA_BLOCKING_ISSUES_ZERO"
    category = "data_quality"
    severity = RuleSeverity.BLOCKING

    def evaluate(self, evidence, config):
        ev = self._find_evidence(evidence, "blocking_issues_count")
        if ev is None:
            return self._result("NOT_APPLICABLE", "No blocking issues count available")
        count = int(ev.value)
        return self._result(
            "PASS" if count == 0 else "FAIL",
            f"Blocking issues: {count}",
            evidence_ids=[ev.evidence_id],
            observed_value=count,
            threshold=0,
            comparison="==",
            recommendation="Fix all blocking data quality issues before proceeding" if count > 0 else None,
        )


class DataContentHashVerifiedRule(BaseRule):
    rule_code = "DATA_CONTENT_HASH_VERIFIED"
    category = "data_quality"
    severity = RuleSeverity.BLOCKING

    def evaluate(self, evidence, config):
        ev = self._find_evidence(evidence, "data_content_hash_match")
        if ev is None:
            return self._result("INCONCLUSIVE", "No data hash verification evidence")
        match = bool(ev.value)
        return self._result(
            "PASS" if match else "FAIL",
            "Data content hash verified" if match else "Data content hash MISMATCH — possible corruption",
            evidence_ids=[ev.evidence_id],
            observed_value=match,
            threshold=True,
            recommendation="Re-ingest data from canonical source" if not match else None,
        )


class DataDateCoverageSufficientRule(BaseRule):
    rule_code = "DATA_DATE_COVERAGE_SUFFICIENT"
    category = "data_quality"
    severity = RuleSeverity.WARNING

    def evaluate(self, evidence, config):
        ev = self._find_evidence(evidence, "valid_dates")
        if ev is None:
            return self._result("NOT_APPLICABLE", "No date coverage evidence")
        dates = int(ev.value)
        sufficient = dates >= config.min_valid_dates
        return self._result(
            "PASS" if sufficient else "FAIL",
            f"Valid dates: {dates} (min: {config.min_valid_dates})",
            evidence_ids=[ev.evidence_id],
            observed_value=dates,
            threshold=config.min_valid_dates,
            comparison=">=",
        )
