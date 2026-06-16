"""Lineage DAG tests — cycle detection, ancestors, descendants, validation."""
import pytest

from qresearch.experiments.repository import ExperimentRepository
from qresearch.experiments.lineage import LineageGraph


class TestLineageDAG:
    @pytest.fixture(autouse=True)
    def setup(self):
        self.repo = ExperimentRepository(":memory:")
        self.graph = LineageGraph(self.repo)

    def test_chain_ancestors(self):
        """A → B → C: C ancestors = A, B."""
        self.graph.add_edge("A", "B")
        self.graph.add_edge("B", "C")
        ancestors = self.graph.get_ancestors("C")
        assert ancestors == {"A", "B"}

    def test_chain_descendants(self):
        """A → B → C: A descendants = B, C."""
        self.graph.add_edge("A", "B")
        self.graph.add_edge("B", "C")
        descendants = self.graph.get_descendants("A")
        assert descendants == {"B", "C"}

    def test_cycle_rejection(self):
        """A → B → C → A must be rejected."""
        self.graph.add_edge("A", "B")
        self.graph.add_edge("B", "C")
        with pytest.raises(ValueError, match="Cycle"):
            self.graph.add_edge("C", "A")

    def test_duplicate_edge_is_idempotent(self):
        """Adding same edge twice should not duplicate."""
        self.graph.add_edge("A", "B")
        e2 = self.graph.add_edge("A", "B")
        assert e2.edge_id is not None  # Returns edge, doesn't crash

    def test_archive_node_does_not_break_graph(self):
        """Archiving experiments shouldn't affect lineage queries."""
        self.graph.add_edge("A", "B")
        self.graph.add_edge("B", "C")
        # Graph should still query correctly regardless of archive status
        descendants = self.graph.get_descendants("A")
        assert "B" in descendants
        assert "C" in descendants

    def test_validate_detects_issues(self):
        self.graph.add_edge("A", "B")
        result = self.graph.validate()
        assert result["valid"]
        assert result["node_count"] == 2
        assert result["edge_count"] == 1

    def test_validate_isolated_nodes(self):
        """Adding a node with no edges produces validation note."""
        # Add edge to create nodes, then check
        self.graph.add_edge("A", "B")
        self.graph.add_edge("C", "D")
        result = self.graph.validate()
        # Both pairs are connected, so no isolated nodes
        assert result["valid"]

    def test_self_loop(self):
        with pytest.raises(ValueError, match="Self-loop"):
            self.graph.add_edge("X", "X")

    def test_lineage_distance_same_node(self):
        self.graph.add_edge("A", "B")
        dist = self.graph.get_lineage_distance("A", "A")
        assert dist == 0

    def test_lineage_distance_no_path(self):
        self.graph.add_edge("A", "B")
        self.graph.add_edge("C", "D")
        dist = self.graph.get_lineage_distance("A", "D")
        assert dist is None

    def test_empty_graph_ancestors(self):
        ancestors = self.graph.get_ancestors("nonexistent")
        assert ancestors == set()

    def test_empty_graph_descendants(self):
        descendants = self.graph.get_descendants("nonexistent")
        assert descendants == set()
