from .nodes import Node, VarNode, NumberNode, FunctionNode

__all__ = ["ASTAnalyzer"]


class ASTAnalyzer:
    """Analyze and compare factor expression ASTs."""

    # ------------------------------------------------------------------
    # Extraction helpers
    # ------------------------------------------------------------------

    @staticmethod
    def extract_variables(node: Node) -> set[str]:
        acc: set[str] = set()
        _walk_vars(node, acc)
        return acc

    @staticmethod
    def extract_functions(node: Node) -> set[str]:
        acc: set[str] = set()
        _walk_funcs(node, acc)
        return acc

    @staticmethod
    def count_nodes(node: Node) -> int:
        n = 1
        for child in node.children():
            n += ASTAnalyzer.count_nodes(child)
        return n

    @staticmethod
    def count_operators(node: Node) -> int:
        """Count function (operator) nodes only."""
        if isinstance(node, FunctionNode):
            return 1 + sum(
                ASTAnalyzer.count_operators(c) for c in node.children()
            )
        return 0

    # ------------------------------------------------------------------
    # Structural hash — preserves variables AND numeric parameters
    # ------------------------------------------------------------------

    @staticmethod
    def structural_hash(node: Node) -> str:
        """Hash that preserves function topology, variable names, and
        numeric parameters.

        Two factors are considered structurally identical only when they
        use the same variables at the same positions with the same
        parameters.  ``ts_mean(close, 20)`` and ``ts_mean(volume, 60)``
        produce **different** hashes.

        Use this as the primary dedup key in the factor zoo.
        """
        if isinstance(node, VarNode):
            return f"V({node.name})"
        if isinstance(node, NumberNode):
            return f"N({_compact_num(node.value)})"
        if isinstance(node, FunctionNode):
            inner = ",".join(
                ASTAnalyzer.structural_hash(a) for a in node.args
            )
            return f"{node.name}({inner})"
        return "?"

    @staticmethod
    def topology_hash(node: Node) -> str:
        """Hash that captures function-call structure only, collapsing
        all variable names to ``$VAR$`` and numbers to ``$NUM$``.

        Useful for detecting "same idea, different variable" patterns.
        ``ts_mean(close, 20)`` and ``ts_mean(volume, 60)`` produce the
        **same** topology hash.
        """
        if isinstance(node, VarNode):
            return "$VAR$"
        if isinstance(node, NumberNode):
            return "$NUM$"
        if isinstance(node, FunctionNode):
            inner = ",".join(
                ASTAnalyzer.topology_hash(a) for a in node.args
            )
            return f"{node.name}({inner})"
        return "?"

    # ------------------------------------------------------------------
    # Subtree matching — used by FactorZoo for dedup
    # ------------------------------------------------------------------

    @staticmethod
    def subtree_match_count(a: Node, b: Node) -> int:
        """Count how many distinct structural sub-trees the two trees
        share (using the full *structural_hash*)."""
        return len(_collect_hashes(a) & _collect_hashes(b))

    @staticmethod
    def topology_match_count(a: Node, b: Node) -> int:
        """Same as ``subtree_match_count`` but uses topology-only hashes."""
        return len(_collect_topology_hashes(a) & _collect_topology_hashes(b))

    @staticmethod
    def is_duplicate(a: Node, b: Node, threshold: int = 8) -> bool:
        """True when *a* and *b* share ≥ *threshold* identically structured
        sub-trees (structural hash)."""
        return ASTAnalyzer.subtree_match_count(a, b) >= threshold


# ------------------------------------------------------------------
# Internal walk helpers
# ------------------------------------------------------------------

def _walk_vars(node: Node, acc: set[str]) -> None:
    if isinstance(node, VarNode):
        acc.add(node.name)
    for child in node.children():
        _walk_vars(child, acc)


def _walk_funcs(node: Node, acc: set[str]) -> None:
    if isinstance(node, FunctionNode):
        acc.add(node.name)
    for child in node.children():
        _walk_funcs(child, acc)


def _collect_hashes(node: Node) -> set[str]:
    hashes: set[str] = {ASTAnalyzer.structural_hash(node)}
    for child in node.children():
        hashes.update(_collect_hashes(child))
    return hashes


def _collect_topology_hashes(node: Node) -> set[str]:
    hashes: set[str] = {ASTAnalyzer.topology_hash(node)}
    for child in node.children():
        hashes.update(_collect_topology_hashes(child))
    return hashes


def _compact_num(value: float) -> str:
    """Print a number as compactly as possible (int when whole)."""
    if value == int(value):
        return str(int(value))
    return f"{value:.6g}"
