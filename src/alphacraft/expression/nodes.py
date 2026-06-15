from dataclasses import dataclass, field


@dataclass(frozen=True)
class Node:
    """Base AST node for factor expressions."""

    def tree_str(self, level: int = 0) -> str:
        indent = "  " * level
        return f"{indent}{self._node_str()}"

    def _node_str(self) -> str:
        return str(self)

    def node_type(self) -> str:
        return self.__class__.__name__

    def children(self) -> tuple["Node", ...]:
        return ()


@dataclass(frozen=True)
class VarNode(Node):
    """Variable reference: e.g., close, open, volume."""
    name: str

    def __str__(self) -> str:
        return self.name

    def _node_str(self) -> str:
        return f"VAR({self.name})"


@dataclass(frozen=True)
class NumberNode(Node):
    """Numeric literal."""
    value: float

    def __str__(self) -> str:
        if self.value == int(self.value):
            return str(int(self.value))
        return str(self.value)

    def _node_str(self) -> str:
        return f"NUM({self.value})"


@dataclass(frozen=True)
class FunctionNode(Node):
    """Function call: f(arg1, arg2, ...)."""
    name: str
    args: tuple["Node", ...] = field(default_factory=tuple)

    def __str__(self) -> str:
        args_str = ", ".join(str(a) for a in self.args)
        return f"{self.name}({args_str})"

    def _node_str(self) -> str:
        return f"FUNC({self.name})"

    def children(self) -> tuple["Node", ...]:
        return self.args
