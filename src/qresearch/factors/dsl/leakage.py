"""Leakage scanner — detects future data, label contamination, non-causal ops."""

from dataclasses import dataclass, field
from enum import StrEnum

from qresearch.factors.dsl.ast import (
    FieldNode,
    Node,
    TimeSeriesOpNode,
)
from qresearch.factors.dsl.tokens import FORBIDDEN_FIELDS


class LeakageSeverity(StrEnum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    BLOCKING = "blocking"


@dataclass
class LeakageIssue:
    code: str
    severity: LeakageSeverity
    node_path: str
    message: str
    evidence: dict = field(default_factory=dict)


@dataclass
class LeakageReport:
    passes: bool
    issues: list[LeakageIssue] = field(default_factory=list)

    @property
    def blocking_issues(self) -> list[LeakageIssue]:
        return [i for i in self.issues if i.severity == LeakageSeverity.BLOCKING]


def scan(node: Node, path: str = "") -> LeakageReport:
    issues = []

    # Check for forbidden fields (future data, labels)
    if isinstance(node, FieldNode):
        if node.name.upper() in FORBIDDEN_FIELDS:
            issues.append(LeakageIssue(
                code="FORBIDDEN_FIELD", severity=LeakageSeverity.BLOCKING,
                node_path=path, message=f"Forbidden field: {node.name}",
            ))
        if node.name in {"OPEN_RAW", "HIGH_RAW", "LOW_RAW", "CLOSE_RAW", "PRECLOSE_RAW"}:
            issues.append(LeakageIssue(
                code="RAW_PRICE_WARNING", severity=LeakageSeverity.WARNING,
                node_path=path, message=f"Raw price field used: {node.name} (prefer adjusted)",
            ))

    # Check time-series operators
    if isinstance(node, TimeSeriesOpNode):
        if node.window is not None and node.window <= 0:
            issues.append(LeakageIssue(
                code="NEGATIVE_WINDOW", severity=LeakageSeverity.BLOCKING,
                node_path=path, message=f"Non-positive window: {node.window}",
            ))

    # Recurse
    for i, child in enumerate(node.children()):
        child_path = f"{path}/{i}" if path else str(i)
        child_report = scan(child, child_path)
        issues.extend(child_report.issues)

    return LeakageReport(passes=not any(i.severity == LeakageSeverity.BLOCKING for i in issues), issues=issues)
