"""Typed, immutable AST for canonical factor DSL.

All node types are frozen dataclasses. Nodes are serializable and
never store DataFrames or execute code.
"""

from dataclasses import dataclass
from enum import StrEnum


class NodeCategory(StrEnum):
    LEAF = "leaf"
    UNARY = "unary"
    BINARY = "binary"
    TIME_SERIES = "time_series"
    CROSS_SECTIONAL = "cross_sectional"


@dataclass(frozen=True)
class Node:
    """Base AST node."""

    def children(self) -> tuple["Node", ...]:
        return ()

    def node_count(self) -> int:
        return 1 + sum(c.node_count() for c in self.children())

    def max_depth(self) -> int:
        child_depth = max((c.max_depth() for c in self.children()), default=0)
        return 1 + child_depth


@dataclass(frozen=True)
class FieldNode(Node):
    """Reference to a data field, e.g. CLOSE_ADJ."""
    name: str  # UPPER_CASE canonical name
    category: NodeCategory = NodeCategory.LEAF


@dataclass(frozen=True)
class NumberNode(Node):
    """Numeric literal."""
    value: float
    category: NodeCategory = NodeCategory.LEAF

    def children(self) -> tuple[Node, ...]:
        from math import isfinite
        if not isfinite(self.value):
            raise ValueError(f"Non-finite number: {self.value}")
        return ()


@dataclass(frozen=True)
class UnaryOpNode(Node):
    """Unary operator: NEG(x), ABS(x), LOG(x), SIGN(x)."""
    op: str
    operand: Node
    category: NodeCategory = NodeCategory.UNARY

    def children(self) -> tuple[Node, ...]:
        return (self.operand,)


@dataclass(frozen=True)
class BinaryOpNode(Node):
    """Binary operator: ADD(x,y), SUB(x,y), MUL(x,y), DIV(x,y), MIN(x,y), MAX(x,y)."""
    op: str
    left: Node
    right: Node
    category: NodeCategory = NodeCategory.BINARY

    def children(self) -> tuple[Node, ...]:
        return (self.left, self.right)


@dataclass(frozen=True)
class TimeSeriesOpNode(Node):
    """Time-series operator: REF(x,n), DELTA(x,n), TS_MEAN(x,n), etc."""
    op: str
    operand: Node
    window: int | None = None
    operand2: Node | None = None  # For TS_CORR/TS_COV
    category: NodeCategory = NodeCategory.TIME_SERIES

    def children(self) -> tuple[Node, ...]:
        result = (self.operand,)
        if self.operand2 is not None:
            result += (self.operand2,)
        return result


@dataclass(frozen=True)
class CrossSectionalOpNode(Node):
    """Cross-sectional operator: CS_RANK(x), CS_ZSCORE(x), WINSORIZE(x,l,u)."""
    op: str
    operand: Node
    lower: float | None = None
    upper: float | None = None
    category: NodeCategory = NodeCategory.CROSS_SECTIONAL

    def children(self) -> tuple[Node, ...]:
        return (self.operand,)
