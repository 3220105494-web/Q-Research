"""Canonical form generation — produces deterministic string representation."""

from qresearch.factors.dsl.ast import (
    BinaryOpNode,
    CrossSectionalOpNode,
    FieldNode,
    Node,
    NumberNode,
    TimeSeriesOpNode,
    UnaryOpNode,
)


def canonicalize(node: Node) -> str:
    """Generate canonical DSL string from AST.

    Same AST always produces the same string.
    """
    if isinstance(node, FieldNode):
        return node.name
    if isinstance(node, NumberNode):
        if node.value == int(node.value):
            return str(int(node.value))
        return f"{node.value:.10g}"
    if isinstance(node, UnaryOpNode):
        return f"{node.op}({canonicalize(node.operand)})"
    if isinstance(node, BinaryOpNode):
        return f"{node.op}({canonicalize(node.left)},{canonicalize(node.right)})"
    if isinstance(node, TimeSeriesOpNode):
        if node.operand2 is not None:
            return f"{node.op}({canonicalize(node.operand)},{canonicalize(node.operand2)},{node.window})"
        return f"{node.op}({canonicalize(node.operand)},{node.window})"
    if isinstance(node, CrossSectionalOpNode):
        if node.lower is not None:
            return f"{node.op}({canonicalize(node.operand)},{node.lower},{node.upper})"
        return f"{node.op}({canonicalize(node.operand)})"
    raise ValueError(f"Unknown node type: {type(node)}")
