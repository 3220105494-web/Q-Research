"""Academic factor benchmark zoo + quality scoring.

Provides:
1. AcademicFactorZoo — standard factors (FF3/FF5, momentum, quality, low-vol)
2. BenchmarkComparator — compare discovered factors against academic baseline
3. FactorQualityScore — composite score for ranking factors

Reference papers:
- Fama & French (1993, 2015): 3-factor and 5-factor models
- Carhart (1997): Momentum factor
- Jegadeesh & Titman (1993): Returns to buying winners
- Ang, Hodrick, Xing & Zhang (2006): Idiosyncratic volatility
- Amihud (2002): Illiquidity and stock returns
"""

import logging
from dataclasses import dataclass, field
from typing import Callable, Optional

from alphacraft.memory.zoo import FactorZoo, FactorLifecycle
from alphacraft.expression.parser import ExpressionParser
from alphacraft.expression.analyzer import ASTAnalyzer

logger = logging.getLogger(__name__)

__all__ = [
    "AcademicFactorZoo", "BenchmarkComparator", "FactorQualityScore",
    "ACADEMIC_FACTORS",
]

# ---------------------------------------------------------------------------
# Academic factor definitions
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AcademicFactor:
    name: str
    expression: str
    category: str          # size, value, momentum, quality, volatility, liquidity
    reference: str         # paper citation
    expected_sign: str     # "positive" or "negative"
    description: str


ACADEMIC_FACTORS: dict[str, AcademicFactor] = {
    # ---- Fama-French Family ----
    "size_smb": AcademicFactor(
        name="Size (SMB)",
        expression="rank(neg(market_cap))",
        category="size",
        reference="Fama & French (1993)",
        expected_sign="positive",
        description="Small-minus-Big: small caps outperform large caps on average",
    ),
    "value_hml": AcademicFactor(
        name="Value (HML)",
        expression="rank(pb_ratio)",
        category="value",
        reference="Fama & French (1993)",
        expected_sign="negative",
        description="High-minus-Low book-to-market: cheap stocks outperform expensive",
    ),
    "profitability_rmw": AcademicFactor(
        name="Profitability (RMW)",
        expression="rank(roe)",
        category="quality",
        reference="Fama & French (2015)",
        expected_sign="positive",
        description="Robust-minus-Weak: profitable firms outperform unprofitable",
    ),
    "investment_cma": AcademicFactor(
        name="Investment (CMA)",
        expression="rank(neg(ts_delta(market_cap, 252)))",
        category="quality",
        reference="Fama & French (2015)",
        expected_sign="positive",
        description="Conservative-minus-Aggressive: low-investment firms outperform",
    ),

    # ---- Momentum ----
    "momentum_12m1m": AcademicFactor(
        name="Momentum (12-1)",
        expression="rank(ts_pct(ts_delay(close, 21), 231))",
        category="momentum",
        reference="Carhart (1997); Jegadeesh & Titman (1993)",
        expected_sign="positive",
        description="12-month momentum skipping most recent month (t-12 to t-2)",
    ),
    "short_reversal": AcademicFactor(
        name="Short-term Reversal",
        expression="rank(neg(ts_pct(ts_delay(close, 1), 5)))",
        category="momentum",
        reference="Jegadeesh (1990); Lehmann (1990)",
        expected_sign="positive",
        description="1-week reversal: 5-day return predicts opposite next-day return",
    ),

    # ---- Quality ----
    "quality_gp": AcademicFactor(
        name="Gross Profitability",
        expression="rank(winsorize(roe, 0.01, 0.99))",
        category="quality",
        reference="Novy-Marx (2013)",
        expected_sign="positive",
        description="Gross profitability (GP/Assets proxy): profitable firms outperform; "
                     "note: uses ROE as available proxy — true GP requires gross_profit/asset data",
    ),
    "quality_accruals": AcademicFactor(
        name="Accruals (Proxy)",
        expression="rank(neg(ts_delta(div(close, ts_delay(close, 20)), 20)))",
        category="quality",
        reference="Sloan (1996)",
        expected_sign="positive",
        description="Low-accrual proxy: negative price momentum relative to 20-day lag; "
                     "true balance-sheet accruals require financial statement data",
    ),

    # ---- Low Volatility ----
    "low_vol": AcademicFactor(
        name="Low Volatility",
        expression="rank(neg(ts_std(close, 60)))",
        category="volatility",
        reference="Ang, Hodrick, Xing & Zhang (2006)",
        expected_sign="positive",
        description="Low-volatility stocks deliver higher risk-adjusted returns",
    ),
    "beta_arb": AcademicFactor(
        name="Betting Against Beta",
        expression="rank(neg(ts_beta(close, market_cap, 252)))",
        category="volatility",
        reference="Frazzini & Pedersen (2014)",
        expected_sign="positive",
        description="Low-beta stocks outperform on a risk-adjusted basis",
    ),

    # ---- Liquidity ----
    "illiquidity": AcademicFactor(
        name="Amihud Illiquidity",
        expression="rank(ts_mean(div(abs(ts_pct(close, 1)), amount), 20))",
        category="liquidity",
        reference="Amihud (2002)",
        expected_sign="positive",
        description="Amihud measure: |return| / dollar_volume; illiquid stocks earn premium",
    ),
    "turnover_effect": AcademicFactor(
        name="Turnover Effect",
        expression="rank(neg(turnover_rate))",
        category="liquidity",
        reference="Datar, Naik & Radcliffe (1998)",
        expected_sign="positive",
        description="Low-turnover stocks outperform high-turnover",
    ),
}

# ---------------------------------------------------------------------------
# Academic Factor Zoo
# ---------------------------------------------------------------------------

class AcademicFactorZoo:
    """Registry of academic benchmark factors for comparison."""

    def __init__(self):
        self.factors = dict(ACADEMIC_FACTORS)

    @property
    def names(self) -> list[str]:
        return [f.name for f in self.factors.values()]

    @property
    def categories(self) -> list[str]:
        return sorted(set(f.category for f in self.factors.values()))

    def get_by_category(self, category: str) -> list[AcademicFactor]:
        return [f for f in self.factors.values() if f.category == category]

    def get_expression(self, key: str) -> Optional[str]:
        f = self.factors.get(key)
        return f.expression if f else None


# ---------------------------------------------------------------------------
# Benchmark Comparator
# ---------------------------------------------------------------------------

@dataclass
class BenchmarkResult:
    factor_id: str
    expression: str
    best_academic_match: str       # which academic factor it most resembles
    topology_similarity: float     # structural similarity score
    category: str                  # inferred category
    is_novel: bool                 # True if no close academic match
    notes: str


class BenchmarkComparator:
    """Compare discovered factors against academic benchmarks."""

    def __init__(self, zoo: FactorZoo):
        self.zoo = zoo
        self.academic = AcademicFactorZoo()

    def compare(
        self,
        factor_id: str,
        parser=None,
    ) -> BenchmarkResult:
        """Compare one factor against all academic benchmarks."""
        record = self.zoo.get(factor_id)

        if parser is None:
            parser = ExpressionParser()

        try:
            candidate = parser.parse(record.expression_str)
        except Exception:
            return BenchmarkResult(
                factor_id=factor_id, expression=record.expression_str,
                best_academic_match="unknown", topology_similarity=0.0,
                category="unknown", is_novel=False,
                notes="Failed to parse expression",
            )

        best_match = None
        best_similarity = 0.0

        # Compare against each academic factor
        # Use Jaccard on non-leaf topology hashes — excludes $VAR$/$NUM$ leaves
        # so rank(volume) and rank(pb_ratio) don't match at 100%
        candidate_nl = _non_leaf_hashes(candidate)

        for key, acad in self.academic.factors.items():
            try:
                acad_expr = parser.parse(acad.expression)
                acad_nl = _non_leaf_hashes(acad_expr)
                if not candidate_nl and not acad_nl:
                    similarity = 0.0
                else:
                    inter = len(candidate_nl & acad_nl)
                    union = len(candidate_nl | acad_nl)
                    similarity = inter / union if union > 0 else 0.0

                if similarity > best_similarity:
                    best_similarity = similarity
                    best_match = acad
            except Exception:
                continue

        if best_match is None:
            return BenchmarkResult(
                factor_id=factor_id, expression=record.expression_str,
                best_academic_match="none", topology_similarity=0.0,
                category="unknown", is_novel=True,
                notes="No match found",
            )

        is_novel = best_similarity < 0.3

        return BenchmarkResult(
            factor_id=factor_id,
            expression=record.expression_str,
            best_academic_match=best_match.name,
            topology_similarity=round(best_similarity, 3),
            category=best_match.category,
            is_novel=is_novel,
            notes=(
                f"Closest to {best_match.name} ({best_match.category}) "
                f"with similarity {best_similarity:.2f}. "
                + ("Novel factor." if is_novel else "Similar to known factor.")
            ),
        )

    def compare_all(self, parser=None) -> list[BenchmarkResult]:
        """Compare all active factors against benchmarks."""
        results = []
        for fid in self.zoo.get_active():
            results.append(self.compare(fid, parser))
        return results

    def get_novel_factors(self, parser=None) -> list[str]:
        """Return IDs of factors with no close academic match."""
        results = self.compare_all(parser)
        return [r.factor_id for r in results if r.is_novel]


# ---------------------------------------------------------------------------
# Factor Quality Score
# ---------------------------------------------------------------------------

@dataclass
class FactorQualityScore:
    """Composite quality score for ranking factors."""

    factor_id: str
    expression: str
    total_score: float          # 0-100 weighted composite
    ic_score: float             # 0-30: IC magnitude
    stability_score: float      # 0-25: IC stability (ICIR)
    novelty_score: float        # 0-20: vs academic benchmarks
    robustness_score: float     # 0-15: IS/OOS consistency
    crowding_penalty: float     # -10-0: crowding penalty
    lifecycle_bonus: float      # 0-10: maturity bonus
    rank: int = 0
    grade: str = "C"            # A+, A, B, C, D


def compute_quality_scores(
    zoo: FactorZoo,
    comparator: Optional[BenchmarkComparator] = None,
    crowding_estimator=None,
    backtest_fn: Optional[Callable[[str], dict]] = None,
) -> list[FactorQualityScore]:
    """Compute quality scores for all active factors.

    Scoring dimensions (weight):
    - IC magnitude (30%): How strong is the signal?
    - IC stability / ICIR (25%): How consistent?
    - Novelty vs academic factors (20%): Is it a new idea?
    - IS/OOS robustness (15%): Does it survive out-of-sample?
    - Crowding penalty (-10% max): Is the signal decaying?
    - Lifecycle bonus (10%): Maturity premium
    """
    if comparator is None:
        comparator = BenchmarkComparator(zoo)

    benchmark_results = {r.factor_id: r for r in comparator.compare_all()}
    crowding_reports = {}
    if crowding_estimator:
        crowding_reports = {r.factor_id: r for r in crowding_estimator.scan_all()}

    scores: list[FactorQualityScore] = []

    for fid in zoo.get_active():
        record = zoo.get(fid)

        # IC score (0-30)
        ic = abs(record.best_ic)
        ic_score = min(ic / 0.06 * 30, 30) if ic > 0 else 0

        # Stability score (0-25)
        icir = abs(record.best_icir)
        stability_score = min(icir / 1.0 * 25, 25)

        # Novelty score (0-20)
        br = benchmark_results.get(fid)
        novelty_score = 20 if (br and br.is_novel) else (10 if br and br.topology_similarity < 0.5 else 3)

        # Robustness score (0-15)
        if backtest_fn:
            try:
                bt = backtest_fn(record.expression_str)
                is_ic = abs(bt.get("ic", 0))
                oos_ic = abs(bt.get("oos_ic", is_ic))
                ratio = oos_ic / max(is_ic, 0.001)
                robustness_score = min(ratio / 1.0 * 15, 15)
            except Exception:
                robustness_score = 7.5  # neutral
        else:
            robustness_score = 7.5

        # Crowding penalty (-10 to 0)
        crowding_penalty = 0.0
        cr = crowding_reports.get(fid)
        if cr:
            crowding_penalty = -cr.crowding_score * 10

        # Lifecycle bonus (0-10)
        lifecycle_bonus = {
            "maturity": 10, "growth": 6, "birth": 3, "decline": 1, "dead": 0,
        }.get(record.lifecycle.value, 0)

        total = ic_score + stability_score + novelty_score + robustness_score + crowding_penalty + lifecycle_bonus
        total = max(0, min(100, total))

        # Grade
        if total >= 85:
            grade = "A+"
        elif total >= 70:
            grade = "A"
        elif total >= 50:
            grade = "B"
        elif total >= 30:
            grade = "C"
        else:
            grade = "D"

        scores.append(FactorQualityScore(
            factor_id=fid,
            expression=record.expression_str[:80],
            total_score=round(total, 1),
            ic_score=round(ic_score, 1),
            stability_score=round(stability_score, 1),
            novelty_score=round(novelty_score, 1),
            robustness_score=round(robustness_score, 1),
            crowding_penalty=round(crowding_penalty, 1),
            lifecycle_bonus=round(lifecycle_bonus, 1),
            grade=grade,
        ))

    # Sort by total score, assign ranks
    scores.sort(key=lambda s: s.total_score, reverse=True)
    for i, s in enumerate(scores):
        s.rank = i + 1

    return scores


# ---------------------------------------------------------------------------
# Non-leaf topology hashing (excludes $VAR$/$NUM$ for better matching)
# ---------------------------------------------------------------------------

def _non_leaf_hashes(node) -> set[str]:
    """Collect topology hashes for function nodes only.

    Leaf nodes ($VAR$, $NUM$) are excluded, so ``rank(volume)`` and
    ``rank(pb_ratio)`` only match at the ``rank(...)`` level, not at 100%.
    """
    from alphacraft.expression.nodes import FunctionNode

    hashes: set[str] = set()
    _collect_nl(node, hashes)
    return hashes


def _collect_nl(node, acc: set[str]) -> None:
    from alphacraft.expression.nodes import FunctionNode

    if isinstance(node, FunctionNode):
        inner = ",".join(
            ASTAnalyzer.topology_hash(a) for a in node.children()
        )
        acc.add(f"{node.name}({inner})")
    for child in node.children():
        _collect_nl(child, acc)
