"""Cross-market factor transfer validation.

Tests whether factors discovered in one market (e.g., CSI 300 A-shares)
generalize to other markets (e.g., S&P 500, CSI 500, Nikkei 225).

Method:
1. Compute factor expression on source market → get IC_src
2. Compute SAME expression on target market → get IC_tgt
3. Transfer ratio = IC_tgt / IC_src
   - ratio > 0.7: strong transfer (factor captures universal effect)
   - ratio 0.3-0.7: partial transfer (market-specific or data-quality limited)
   - ratio < 0.3: no transfer (market-specific anomaly or overfitting)

Reference: "Empirical Asset Pricing via Machine Learning" (Gu, Kelly, Xiu 2020)
and "Characteristics Are Covariances" (Kelly, Pruitt, Su 2019).
"""

import logging
from dataclasses import dataclass
from typing import Callable, Optional

from alphacraft.memory.zoo import FactorZoo

logger = logging.getLogger(__name__)

__all__ = ["CrossMarketValidator", "TransferResult"]


@dataclass
class TransferResult:
    factor_id: str
    source_market: str
    target_market: str
    source_ic: float
    target_ic: float
    transfer_ratio: float          # target_ic / source_ic
    is_universal: bool             # transfer_ratio > 0.7
    is_partial: bool               # 0.3 < transfer_ratio <= 0.7
    is_market_specific: bool       # transfer_ratio <= 0.3
    details: str


class CrossMarketValidator:
    """Validate factor transferability across markets.

    Parameters
    ----------
    zoo: FactorZoo
        Factor registry.
    backtest_fns: dict[str, Callable[[str], dict]]
        Mapping of market name → backtest function.
        Each function takes an expression string and returns a dict with 'ic'.
    """

    def __init__(
        self,
        zoo: FactorZoo,
        backtest_fns: dict[str, Callable[[str], dict]],
    ):
        self.zoo = zoo
        self.backtest_fns = backtest_fns

    def validate(
        self,
        factor_id: str,
        source_market: str,
        target_markets: list[str],
    ) -> list[TransferResult]:
        """Test a factor across target markets.

        Returns one TransferResult per target market.
        """
        record = self.zoo.get(factor_id)
        expr_str = record.expression_str
        results: list[TransferResult] = []

        # Get source IC (from stored history + backtest)
        source_bt = self._backtest(source_market, expr_str)
        source_ic = abs(source_bt.get("ic", 0))

        if source_ic < 0.005:
            logger.warning("Source IC too low (%.4f) for %s in %s — skipping transfer test",
                           source_ic, factor_id, source_market)
            return []

        for target in target_markets:
            if target == source_market:
                continue

            target_bt = self._backtest(target, expr_str)
            target_ic = abs(target_bt.get("ic", 0))
            ratio = target_ic / max(source_ic, 1e-6)

            result = TransferResult(
                factor_id=factor_id,
                source_market=source_market,
                target_market=target,
                source_ic=round(source_ic, 4),
                target_ic=round(target_ic, 4),
                transfer_ratio=round(ratio, 3),
                is_universal=ratio > 0.7,
                is_partial=0.3 < ratio <= 0.7,
                is_market_specific=ratio <= 0.3,
                details=(
                    f"{expr_str}: {source_market} IC={source_ic:.4f} → "
                    f"{target} IC={target_ic:.4f} (ratio={ratio:.2f})"
                ),
            )
            results.append(result)

            logger.info("Transfer %s→%s: ratio=%.2f, universal=%s",
                        source_market, target, ratio, result.is_universal)

        return results

    def validate_all_active(
        self,
        source_market: str,
        target_markets: list[str],
        min_source_ic: float = 0.02,
    ) -> list[TransferResult]:
        """Validate all active factors with sufficient IC."""
        all_results: list[TransferResult] = []
        for fid in self.zoo.get_active():
            record = self.zoo.get(fid)
            if record.best_ic >= min_source_ic:
                results = self.validate(fid, source_market, target_markets)
                all_results.extend(results)
        return all_results

    def get_universal_factors(
        self,
        source_market: str,
        target_markets: list[str],
    ) -> list[str]:
        """Return factor IDs that transfer to ALL target markets."""
        results = self.validate_all_active(source_market, target_markets)
        # Group by factor
        by_factor: dict[str, list[TransferResult]] = {}
        for r in results:
            by_factor.setdefault(r.factor_id, []).append(r)

        universal = []
        for fid, transfers in by_factor.items():
            if all(t.is_universal or t.is_partial for t in transfers):
                universal.append(fid)
        return universal

    def _backtest(self, market: str, expr: str) -> dict:
        """Run backtest on a specific market."""
        fn = self.backtest_fns.get(market)
        if fn is None:
            logger.warning("No backtest function for market '%s' — using default", market)
            fn = self.backtest_fns.get("default", lambda e: {"ic": 0.0})
        try:
            return fn(expr)
        except Exception as e:
            logger.warning("Backtest failed for %s on %s: %s", expr, market, e)
            return {"ic": 0.0}
