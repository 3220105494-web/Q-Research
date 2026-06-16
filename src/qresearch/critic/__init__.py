"""Deterministic Critic Rule Engine — evidence collection, rules, decision, reporting."""
from qresearch.critic.engine import CriticEngine
from qresearch.critic.evidence import EvidenceCollector
from qresearch.critic.hashing import compute_critic_id, evidence_hash
from qresearch.critic.models import (
    CriticArtifact,
    CriticConfig,
    CriticDecision,
    CriticMode,
    DecisionOutcome,
    EvidenceRecord,
    EvidenceScope,
    ReportModel,
    RuleCategory,
    RuleResult,
    RuleSeverity,
    RuleStatus,
)
from qresearch.critic.rendering import render_html, render_markdown
from qresearch.critic.reports import build_report_model
from qresearch.critic.service import CriticService

__all__ = [
    "CriticArtifact", "CriticConfig", "CriticDecision", "CriticMode",
    "DecisionOutcome", "EvidenceRecord", "EvidenceScope", "ReportModel",
    "RuleCategory", "RuleResult", "RuleSeverity", "RuleStatus",
    "EvidenceCollector", "CriticEngine", "CriticService",
    "build_report_model", "render_html", "render_markdown",
    "compute_critic_id", "evidence_hash",
]
