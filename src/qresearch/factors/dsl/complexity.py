"""Complexity check — rejects expressions exceeding resource limits."""

from dataclasses import dataclass, field

from qresearch.factors.dsl.ast import (
    CrossSectionalOpNode,
    FieldNode,
    Node,
    TimeSeriesOpNode,
)

DEFAULT_CONFIG = {
    "max_nodes": 100,
    "max_depth": 20,
    "max_window": 252,
    "max_expression_length": 4096,
    "max_distinct_fields": 12,
}


@dataclass
class ComplexityReport:
    passes: bool
    node_count: int = 0
    max_depth: int = 0
    largest_window: int = 0
    distinct_fields: int = 0
    operator_counts: dict = field(default_factory=dict)
    issues: list[str] = field(default_factory=list)


def check(node: Node, expression: str, config: dict | None = None) -> ComplexityReport:
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    issues = []

    nc = node.node_count()
    md = node.max_depth()
    fields = _collect_fields(node)
    windows = _collect_windows(node)
    lw = max(windows) if windows else 0
    ops = _count_operators(node)

    if nc > cfg["max_nodes"]:
        issues.append(f"Node count {nc} exceeds max {cfg['max_nodes']}")
    if md > cfg["max_depth"]:
        issues.append(f"Depth {md} exceeds max {cfg['max_depth']}")
    if lw > cfg["max_window"]:
        issues.append(f"Window {lw} exceeds max {cfg['max_window']}")
    if len(expression) > cfg["max_expression_length"]:
        issues.append(f"Expression length {len(expression)} exceeds max {cfg['max_expression_length']}")
    if len(fields) > cfg["max_distinct_fields"]:
        issues.append(f"Distinct fields {len(fields)} exceeds max {cfg['max_distinct_fields']}")

    return ComplexityReport(
        passes=len(issues) == 0,
        node_count=nc, max_depth=md, largest_window=lw,
        distinct_fields=len(fields), operator_counts=ops, issues=issues,
    )


def _collect_fields(node: Node) -> set[str]:
    acc = set()
    if isinstance(node, FieldNode):
        acc.add(node.name)
    for c in node.children():
        acc.update(_collect_fields(c))
    return acc


def _collect_windows(node: Node) -> list[int]:
    acc = []
    if isinstance(node, TimeSeriesOpNode) and node.window is not None:
        acc.append(node.window)
    for c in node.children():
        acc.extend(_collect_windows(c))
    return acc


def _count_operators(node: Node) -> dict[str, int]:
    counts = {}
    t = type(node).__name__ if not isinstance(node, (FieldNode, CrossSectionalOpNode)) else node.__class__.__name__
    if not isinstance(node, (FieldNode,)):
        name = getattr(node, "op", t)
        counts[name] = counts.get(name, 0) + 1
    for c in node.children():
        for k, v in _count_operators(c).items():
            counts[k] = counts.get(k, 0) + v
    return counts
