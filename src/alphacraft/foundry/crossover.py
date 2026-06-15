"""Three-route crossover — exchange top factors between discovery routes.

LLM route → provides seed hypotheses (economic intuition)
GFlowNet route → explores neighborhoods of seeds (diversity)
GAN route → validates and generates high-throughput candidates

Every N rounds, each route shares its top-K factors with the others.
"""

import logging
from typing import Callable

from alphacraft.expression.parser import ExpressionParser
from alphacraft.memory.zoo import FactorZoo

logger = logging.getLogger(__name__)

__all__ = ["CrossoverOrchestrator"]


class CrossoverOrchestrator:
    """Coordinates three factor discovery routes with periodic exchange.

    Routes:
    - Route A (LLM): hypothesis-driven, produces 5-15 factors per run
    - Route B (GFN): diversity-driven, explores expression space
    - Route C (GAN): adversarial, high-throughput screening
    """

    def __init__(
        self,
        zoo: FactorZoo,
        parser: ExpressionParser,
        exchange_interval: int = 3,
        top_k: int = 5,
    ):
        self.zoo = zoo
        self.parser = parser
        self.exchange_interval = exchange_interval
        self.top_k = top_k

        # Shared seed pool
        self._seed_pool: list[str] = []

    def exchange(
        self,
        round_num: int,
        route_a_factors: list[str],
        route_b_factors: list[str],
        route_c_factors: list[str],
    ) -> dict[str, list[str]]:
        """Exchange top factors between routes.

        Returns dict with seeds for each route:
        {"a_seeds": [...], "b_seeds": [...], "c_seeds": [...]}
        """
        if round_num % self.exchange_interval != 0:
            return {"a_seeds": [], "b_seeds": [], "c_seeds": []}

        # Collect top factors from each route (by IC)
        def top_by_ic(fids: list[str], k: int) -> list[str]:
            records = [(fid, self.zoo.get(fid).best_ic) for fid in fids]
            records.sort(key=lambda x: x[1], reverse=True)
            return [r[0] for r in records[:k]]

        a_top = top_by_ic(route_a_factors, self.top_k)
        b_top = top_by_ic(route_b_factors, self.top_k)
        c_top = top_by_ic(route_c_factors, self.top_k)

        # Add to shared pool
        all_new = set(a_top + b_top + c_top)
        self._seed_pool = list(dict.fromkeys(self._seed_pool + list(all_new)))[-50:]

        # Route A (LLM) gets B and C's top factors as in-context examples
        a_seeds = [self.zoo.get(fid).expression_str for fid in (b_top + c_top)]

        # Route B (GFN) gets A and C's expressions as exploration seeds
        b_seeds = [self.zoo.get(fid).expression_str for fid in (a_top + c_top)]

        # Route C (GAN) gets A and B's factors for the predictor's training set
        c_seeds = [self.zoo.get(fid).expression_str for fid in (a_top + b_top)]

        logger.info(
            "Crossover round %d: A→%d, B→%d, C→%d, pool=%d",
            round_num, len(a_seeds), len(b_seeds), len(c_seeds), len(self._seed_pool),
        )

        return {"a_seeds": a_seeds, "b_seeds": b_seeds, "c_seeds": c_seeds}

    def get_diverse_subset(self, n: int = 10) -> list[str]:
        """Get a diversity-filtered subset of the seed pool.

        Uses topology hash to avoid returning near-duplicate seeds.
        """
        if not self._seed_pool:
            return []

        seen_hashes: set[str] = set()
        diverse: list[str] = []

        from alphacraft.expression.analyzer import ASTAnalyzer

        for fid in self._seed_pool:
            try:
                record = self.zoo.get(fid)
                expr = self.parser.parse(record.expression_str)
                th = ASTAnalyzer.topology_hash(expr)
                if th not in seen_hashes:
                    seen_hashes.add(th)
                    diverse.append(record.expression_str)
                    if len(diverse) >= n:
                        break
            except Exception:
                continue

        return diverse
