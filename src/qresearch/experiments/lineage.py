"""Factor lineage tracking — DAG of factor derivation with cycle detection."""

from typing import Any

import networkx as nx

from qresearch.experiments.hashing import lineage_hash
from qresearch.experiments.models import LineageEdge
from qresearch.experiments.repository import ExperimentRepository


class LineageGraph:
    """Tracks factor derivation relationships as a directed graph."""

    def __init__(self, repo: ExperimentRepository):
        self.repo = repo
        self._graph = nx.DiGraph()

    def add_edge(self, parent_hash: str, child_hash: str,
                 operation: str = "", parameters: dict[str, Any] | None = None,
                 experiment_id: str = "", metadata: dict[str, Any] | None = None) -> LineageEdge:
        """Add a lineage edge from parent to child factor.

        Raises ValueError if the edge would create a cycle.
        """
        edge_id = lineage_hash(parent_hash, child_hash, operation, parameters or {})
        edge = LineageEdge(
            edge_id=f"edge_{edge_id[:12]}",
            parent_factor_hash=parent_hash,
            child_factor_hash=child_hash,
            operation=operation,
            parameters=parameters or {},
            experiment_id=experiment_id,
            metadata=metadata or {},
        )

        # Check for self-loop
        if parent_hash == child_hash:
            raise ValueError(f"Self-loop detected: {parent_hash} -> {child_hash}")

        # Add to internal graph and check for cycles
        self._graph.add_edge(parent_hash, child_hash)
        if not nx.is_directed_acyclic_graph(self._graph):
            self._graph.remove_edge(parent_hash, child_hash)
            raise ValueError(
                f"Cycle detected when adding edge {parent_hash} -> {child_hash}"
            )

        self.repo.save_lineage_edge(edge)
        return edge

    def get_children(self, factor_hash: str) -> list[LineageEdge]:
        """Get direct children (derived factors) of a factor."""
        return self.repo.get_children(factor_hash)

    def get_parents(self, factor_hash: str) -> list[LineageEdge]:
        """Get direct parents (source factors) of a factor."""
        return self.repo.get_parents(factor_hash)

    def get_ancestors(self, factor_hash: str) -> set[str]:
        """Get all ancestors (recursive parents) of a factor."""
        self._ensure_graph_loaded()
        if factor_hash not in self._graph:
            return set()
        return set(nx.ancestors(self._graph, factor_hash))

    def get_descendants(self, factor_hash: str) -> set[str]:
        """Get all descendants (recursive children) of a factor."""
        self._ensure_graph_loaded()
        if factor_hash not in self._graph:
            return set()
        return set(nx.descendants(self._graph, factor_hash))

    def get_lineage_distance(self, hash_a: str, hash_b: str) -> int | None:
        """Shortest path distance between two factors in the lineage graph.

        Returns None if no path exists.
        """
        self._ensure_graph_loaded()
        try:
            path: int = nx.shortest_path_length(self._graph, hash_a, hash_b)
            return path
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return None

    def get_root_factors(self) -> list[str]:
        """Get factors with no parents (source factors)."""
        self._ensure_graph_loaded()
        return [n for n in self._graph.nodes() if self._graph.in_degree(n) == 0]

    def get_leaf_factors(self) -> list[str]:
        """Get factors with no children (terminal factors)."""
        self._ensure_graph_loaded()
        return [n for n in self._graph.nodes() if self._graph.out_degree(n) == 0]

    def get_subgraph(self, root_hash: str, depth: int = 3) -> dict[str, Any]:
        """Get a subgraph rooted at a factor, limited by depth.

        Returns dict with 'nodes' and 'edges' for visualization.
        """
        self._ensure_graph_loaded()
        if root_hash not in self._graph:
            return {"nodes": [], "edges": []}

        # BFS limited by depth
        nodes = {root_hash}
        frontier = {root_hash}
        for _ in range(depth):
            next_frontier = set()
            for n in frontier:
                next_frontier.update(self._graph.successors(n))
            nodes.update(next_frontier)
            frontier = next_frontier

        subgraph = self._graph.subgraph(nodes)
        edges = [(u, v) for u, v in subgraph.edges()]
        return {"nodes": list(nodes), "edges": edges}

    def validate(self) -> dict[str, Any]:
        """Validate the lineage graph. Returns dict with validation results."""
        self._ensure_graph_loaded()
        issues = []

        if not nx.is_directed_acyclic_graph(self._graph):
            issues.append("Graph contains cycles")

        # Check isolated nodes (no parent and no children)
        isolated = [
            n for n in self._graph.nodes()
            if self._graph.in_degree(n) == 0 and self._graph.out_degree(n) == 0
        ]
        if isolated:
            issues.append(f"Found {len(isolated)} isolated factor nodes")

        return {
            "valid": len(issues) == 0,
            "node_count": self._graph.number_of_nodes(),
            "edge_count": self._graph.number_of_edges(),
            "issues": issues,
        }

    def _ensure_graph_loaded(self) -> None:
        """Load all edges from repository into the graph."""
        if self._graph.number_of_edges() == 0:
            edges = self.repo.get_all_edges()
            for e in edges:
                self._graph.add_edge(e.parent_factor_hash, e.child_factor_hash)
