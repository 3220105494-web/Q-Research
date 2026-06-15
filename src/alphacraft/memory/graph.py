"""Factor Knowledge Graph — factor-market_state relationships.

Nodes:
- Factor nodes: each registered factor
- Regime nodes: market states (Bull, Bear, HighVol, LowVol, etc.)
- Sector nodes: industry groupings

Edges:
- Factor → Regime: edge weight = mean IC in that regime
- Factor → Factor: edge weight = return correlation
- Factor → Sector: edge weight = exposure

Use cases:
- "Which factors work best in high-volatility bear markets?"
- "What is the most diverse set of 5 factors for current conditions?"
- "Is this new factor adding anything beyond what we already have?"
"""

import logging
from typing import Optional

import networkx as nx

from alphacraft.memory.zoo import FactorZoo, FactorLifecycle

logger = logging.getLogger(__name__)

__all__ = ["FactorGraph"]


class FactorGraph:
    """Knowledge graph connecting factors to market regimes and each other."""

    def __init__(self, zoo: FactorZoo):
        self.zoo = zoo
        self.graph = nx.MultiDiGraph()

        # Create regime nodes
        self._init_regime_nodes()

    def _init_regime_nodes(self) -> None:
        """Create standard regime nodes."""
        regimes = [
            ("Bull", "Up-trending market, > 200-day MA"),
            ("Bear", "Down-trending market, < 200-day MA"),
            ("HighVol", "VIX / realized vol above 75th percentile"),
            ("LowVol", "VIX / realized vol below 25th percentile"),
            ("Momentum", "Strong cross-sectional momentum prevails"),
            ("Reversal", "Mean-reversion dominates"),
            ("Expansion", "Economic expansion phase"),
            ("Contraction", "Economic contraction / recession"),
        ]
        for name, desc in regimes:
            self.graph.add_node(name, type="regime", description=desc)

    # ------------------------------------------------------------------
    # Factor → Regime edges
    # ------------------------------------------------------------------

    def add_factor_performance(
        self,
        factor_id: str,
        regime: str,
        ic: float,
        icir: float,
    ) -> None:
        """Record factor IC in a specific market regime."""
        if factor_id not in self.zoo:
            return
        if not self.graph.has_node(regime):
            self.graph.add_node(regime, type="regime")

        self.graph.add_edge(
            factor_id, regime,
            key="performs_in",
            ic=ic, icir=icir,
        )

    # ------------------------------------------------------------------
    # Factor → Factor edges (correlation)
    # ------------------------------------------------------------------

    def add_factor_correlation(
        self,
        fid_a: str,
        fid_b: str,
        correlation: float,
    ) -> None:
        """Record return correlation between two factors."""
        if fid_a == fid_b:
            return
        self.graph.add_edge(
            fid_a, fid_b,
            key="correlated_with",
            weight=abs(correlation),
            correlation=correlation,
        )

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def get_best_factors_for_regime(
        self,
        regime: str,
        min_ic: float = 0.02,
        top_n: int = 10,
    ) -> list[tuple[str, float]]:
        """Return top-N factors for a given regime, sorted by IC."""
        if not self.graph.has_node(regime):
            return []

        scores: list[tuple[str, float]] = []
        for fid, _, data in self.graph.in_edges(regime, data=True):
            if data.get("ic", 0) >= min_ic:
                # Only return active factors
                try:
                    record = self.zoo.get(fid)
                    if record.lifecycle != FactorLifecycle.DEAD:
                        scores.append((fid, data["ic"]))
                except KeyError:
                    continue

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_n]

    def get_most_similar_factors(
        self,
        factor_id: str,
        top_n: int = 5,
    ) -> list[tuple[str, float]]:
        """Return factors most correlated with the given one."""
        neighbors: list[tuple[str, float]] = []
        for _, neighbor, data in self.graph.out_edges(factor_id, data=True):
            if data.get("key") == "correlated_with":
                neighbors.append((neighbor, abs(data.get("correlation", 0))))
        neighbors.sort(key=lambda x: x[1], reverse=True)
        return neighbors[:top_n]

    def get_diverse_portfolio(
        self,
        n: int = 5,
        max_corr: float = 0.3,
    ) -> list[str]:
        """Select N factors with pairwise correlation ≤ max_corr.

        Simple greedy selection: pick best IC, then add next best that
        is uncorrelated with all already-selected.
        """
        active = self.zoo.get_active()
        if not active:
            return []

        # Sort by IC
        scored = [(fid, self.zoo.get(fid).best_ic) for fid in active]
        scored.sort(key=lambda x: x[1], reverse=True)

        selected: list[str] = []
        for fid, _ in scored:
            # Check correlation with all selected
            ok = True
            for s in selected:
                corr = self._get_correlation(fid, s)
                if corr is not None and abs(corr) > max_corr:
                    ok = False
                    break
            if ok:
                selected.append(fid)
                if len(selected) >= n:
                    break

        return selected

    def get_regime(self, factor_id: str) -> Optional[str]:
        """Get the best-performing regime for a factor."""
        best_regime: Optional[str] = None
        best_ic = -999.0
        for _, regime, data in self.graph.out_edges(factor_id, data=True):
            if data.get("key") == "performs_in" and data.get("ic", -999) > best_ic:
                best_ic = data["ic"]
                best_regime = regime
        return best_regime

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _get_correlation(self, fid_a: str, fid_b: str) -> Optional[float]:
        """Look up stored correlation between two factors."""
        for _, _, data in self.graph.out_edges(fid_a, data=True):
            if data.get("key") == "correlated_with":
                if _ in [fid_b]:
                    return data.get("correlation")
        return None

    @property
    def num_factors(self) -> int:
        return sum(1 for n in self.graph.nodes if self.graph.nodes[n].get("type") != "regime")

    @property
    def num_regimes(self) -> int:
        return sum(1 for n, d in self.graph.nodes(data=True) if d.get("type") == "regime")
