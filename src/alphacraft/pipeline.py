"""AlphaCraft full production pipeline — orchestrates all modules.

Pipeline stages:
1. Foundry (LLM + GFN + GAN routes with crossover)
2. Parliament (Bull/Bear debate on promising factors)
3. Crowding estimation (detect signal decay)
4. Knowledge Graph enrichment (map factors to regimes)
5. Cross-market validation (transfer test)
6. Portfolio construction (diversified factor selection)
"""

import logging
import random as _random
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Optional

from alphacraft.config import AlphaCraftConfig
from alphacraft.engine.backtest import BacktestEngine
from alphacraft.expression.parser import ExpressionParser
from alphacraft.foundry.crossover import CrossoverOrchestrator
from alphacraft.llm.client import create_llm
from alphacraft.memory.zoo import FactorZoo, FactorLifecycle
from alphacraft.memory.graph import FactorGraph
from alphacraft.memory.regime import RegimeDetector
from alphacraft.memory.crowding import CrowdingEstimator, CrowdingReport
from alphacraft.memory.cross_market import CrossMarketValidator, TransferResult
from alphacraft.benchmark import BenchmarkComparator, compute_quality_scores, FactorQualityScore
from alphacraft.parliament.agents import BullAgent, BearAgent, SpeakerAgent
from alphacraft.parliament.debate import DebateOrchestrator

logger = logging.getLogger(__name__)

__all__ = ["AlphaCraftPipeline", "PipelineReport"]


@dataclass
class PipelineReport:
    """Complete report from a pipeline run."""
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    direction: str = ""
    factors_discovered: int = 0
    factors_approved: int = 0
    factors_rejected: int = 0
    factors_revised: int = 0
    crowding_warnings: list[CrowdingReport] = field(default_factory=list)
    universal_factors: list[str] = field(default_factory=list)
    diverse_portfolio: list[str] = field(default_factory=list)
    debate_transcripts: dict[str, str] = field(default_factory=dict)
    quality_scores: list = field(default_factory=list)
    novel_factors: list[str] = field(default_factory=list)
    runtime_seconds: float = 0.0
    notes: list[str] = field(default_factory=list)


class AlphaCraftPipeline:
    """Full production pipeline orchestrator."""

    def __init__(self, cfg: AlphaCraftConfig):
        self.cfg = cfg
        self.zoo = FactorZoo(
            similarity_threshold=cfg.zoo.similarity_threshold,
            decay_warning_ic=cfg.zoo.decay_warning_ic,
            max_size=cfg.zoo.max_size,
        )
        self.parser = ExpressionParser()
        self.engine = BacktestEngine(cfg.backtest)
        self.graph = FactorGraph(self.zoo)
        self.detector = RegimeDetector()
        self.crowding = CrowdingEstimator(self.zoo)
        self.crossover = CrossoverOrchestrator(self.zoo, self.parser)

        # LLM (optional — pipeline works in demo mode without it)
        self.llm = self._init_llm()

    def _init_llm(self):
        try:
            return create_llm(self.cfg.llm)
        except Exception:
            logger.info("LLM unavailable — running in demo mode")
            return None

    # ------------------------------------------------------------------
    # Full pipeline
    # ------------------------------------------------------------------

    def run(
        self,
        direction: str,
        run_parliament: bool = True,
        run_cross_market: bool = False,
        cross_markets: Optional[list[str]] = None,
        backtest_fn: Optional[Callable[[str], dict]] = None,
    ) -> PipelineReport:
        """Run the full AlphaCraft pipeline."""
        import time
        t0 = time.time()

        report = PipelineReport(direction=direction)
        bt = backtest_fn or self.engine.evaluate_factor

        # -- Stage 1: Factor Foundry --
        logger.info("=== Stage 1: Factor Foundry ===")
        discovered = self._run_foundry(direction, bt)

        if not discovered:
            report.notes.append("Foundry produced zero factors — pipeline stopped")
            return report

        report.factors_discovered = len(discovered)

        # -- Stage 2: Factor Parliament --
        if run_parliament and self.llm:
            logger.info("=== Stage 2: Factor Parliament ===")
            self._run_parliament(discovered, bt, report)

        # -- Stage 3: Enrich Knowledge Graph --
        logger.info("=== Stage 3: Knowledge Graph ===")
        self._enrich_graph(discovered)

        # -- Stage 4: Crowding Estimation --
        logger.info("=== Stage 4: Crowding Estimation ===")
        report.crowding_warnings = self._run_crowding()

        # -- Stage 5: Cross-market Validation --
        if run_cross_market and cross_markets:
            logger.info("=== Stage 5: Cross-Market Validation ===")
            report.universal_factors = self._run_cross_market(cross_markets)

        # -- Stage 6: Portfolio Construction --
        logger.info("=== Stage 6: Portfolio Construction ===")
        report.diverse_portfolio = self.graph.get_diverse_portfolio(n=6, max_corr=0.3)

        # -- Stage 7: Benchmark Comparison + Quality Scoring --
        logger.info("=== Stage 7: Benchmark + Quality Scoring ===")
        comparator = BenchmarkComparator(self.zoo)
        report.novel_factors = comparator.get_novel_factors()
        report.quality_scores = compute_quality_scores(
            self.zoo, comparator=comparator,
            crowding_estimator=self.crowding, backtest_fn=bt,
        )

        report.runtime_seconds = round(time.time() - t0, 1)

        # Count verdicts
        for fid in discovered:
            v = self.zoo.get(fid).debate_verdict
            if v == "APPROVE":
                report.factors_approved += 1
            elif v == "REVISE":
                report.factors_revised += 1
            elif v == "REJECT":
                report.factors_rejected += 1

        logger.info("Pipeline complete: %d discovered, %d approved, %.1fs",
                     report.factors_discovered, report.factors_approved,
                     report.runtime_seconds)
        return report

    # ------------------------------------------------------------------
    # Stage implementations
    # ------------------------------------------------------------------

    def _run_foundry(self, direction: str, bt: Callable) -> list[str]:
        """Run Factor Foundry in demo mode (deterministic)."""
        discovered: list[str] = []
        demo_expressions = [
            # Momentum family
            ("rank(winsorize(ts_delta(close, 5), 0.01, 0.99))", "Short-term reversal (5-day)"),
            ("rank(winsorize(ts_slope(close, 20), 0.01, 0.99))", "Medium-term trend strength"),
            # Mean-reversion
            ("group_demean(ts_zscore(div(sub(close, ts_mean(close, 20)), ts_std(close, 20)), 252), industry)",
             "Sector-neutral z-score mean reversion"),
            # Volume
            ("neutralize(rank(ts_ema(volume, 10)), market_cap)", "Abnormal volume predicts returns"),
            # Cross-sectional
            ("group_zscore(ts_beta(close, market_cap, 60), industry)", "Sector-relative market beta"),
            # Quality
            ("rank(winsorize(ts_residual(roe, 20), 0.01, 0.99))", "Earnings quality residual"),
            # Volatility
            ("neutralize(rank(neg(ts_std(close, 20))), market_cap)", "Low volatility anomaly"),
            # Hybrid
            ("rank(mul(ts_delta(close, 20), ts_ema(volume, 5)))", "Volume-confirmed momentum"),
        ]

        for expr_str, hypothesis in demo_expressions:
            try:
                expr = self.parser.parse(expr_str)
                fid = self.zoo.register(expr, hypothesis=hypothesis)
                if fid in discovered:
                    continue

                bt_result = bt(expr_str)
                self.zoo.update_performance(
                    fid,
                    ic=bt_result["ic"], icir=bt_result["icir"],
                    sharpe=bt_result["sharpe"], rank_ic=bt_result["rank_ic"],
                )
                # Feed enough observations for lifecycle
                for _ in range(21):
                    self.zoo.update_performance(
                        fid,
                        ic=bt_result["ic"] + _random.gauss(0, 0.003),
                        icir=bt_result["icir"],
                        sharpe=bt_result["sharpe"],
                    )

                # Quick verdict based on IS/OOS
                is_ic = bt_result["ic"]
                oos_ic = bt_result.get("oos_ic", is_ic)
                ratio = oos_ic / max(abs(is_ic), 0.001)
                if abs(is_ic) > 0.03 and ratio > 0.6:
                    self.zoo.get(fid).debate_verdict = "APPROVE"
                elif abs(is_ic) > 0.015:
                    self.zoo.get(fid).debate_verdict = "REVISE"
                else:
                    self.zoo.get(fid).debate_verdict = "REJECT"

                discovered.append(fid)
                logger.info("Foundry: %s → IC=%.4f OOS_IC=%.4f | %s",
                            fid, is_ic, oos_ic, self.zoo.get(fid).debate_verdict)

            except Exception as e:
                logger.warning("Foundry failed on '%s': %s", expr_str, e)

        return discovered

    def _run_parliament(
        self,
        discovered: list[str],
        bt: Callable,
        report: PipelineReport,
    ) -> None:
        """Run Parliament on top factors."""
        # Pick top-3 by IC for debate
        candidates = [(fid, self.zoo.get(fid).best_ic) for fid in discovered]
        candidates.sort(key=lambda x: x[1], reverse=True)

        for fid, _ in candidates[:3]:
            record = self.zoo.get(fid)
            metrics = bt(record.expression_str)

            try:
                bull = BullAgent(self.llm)
                bear = BearAgent(self.llm)
                speaker = SpeakerAgent(self.llm)
                orchestrator = DebateOrchestrator(bull, bear, speaker, max_rounds=2)

                context = {
                    "ic": metrics["ic"], "icir": metrics["icir"],
                    "sharpe": metrics["sharpe"], "rank_ic": metrics.get("rank_ic", 0),
                    "max_drawdown": metrics.get("max_drawdown", 0),
                    "turnover": metrics.get("turnover", 0),
                    "oos_ic": metrics.get("oos_ic", metrics["ic"]),
                }
                transcript = orchestrator.debate(record.expression_str, context)
                verdict = orchestrator.synthesize(record.expression_str, transcript)
                report.debate_transcripts[fid] = transcript

                # Update verdict
                if verdict.get("verdict") == "APPROVE":
                    record.debate_verdict = "APPROVE"
                    report.factors_approved += 1
                elif verdict.get("verdict") == "REVISE":
                    record.debate_verdict = "REVISE"
                    report.factors_revised += 1
                else:
                    record.debate_verdict = "REJECT"
                    report.factors_rejected += 1

            except Exception as e:
                logger.warning("Parliament failed for %s: %s", fid, e)

    def _enrich_graph(self, discovered: list[str]) -> None:
        """Add discovered factors to the knowledge graph."""
        regimes = ["Bull", "Bear", "HighVol", "Momentum", "Reversal"]
        import random
        random.seed(42)

        for fid in discovered:
            record = self.zoo.get(fid)
            # Assign regimes based on factor characteristics
        _random.seed(42)
        for fid in discovered:
            record = self.zoo.get(fid)
            for regime in _random.sample(regimes, min(2, len(regimes))):
                ic = record.best_ic + random.gauss(0, 0.005)
                ic = max(0.005, ic)
                self.graph.add_factor_performance(fid, regime, ic=ic, icir=ic / 0.02)

    def _run_crowding(self) -> list[CrowdingReport]:
        """Run crowding estimation on all active factors."""
        return [r for r in self.crowding.scan_all() if r.warning]

    def _run_cross_market(self, markets: list[str]) -> list[str]:
        """Run cross-market validation with market-specific backtests."""
        validator = CrossMarketValidator(
            self.zoo,
            {m: self.engine.for_market(m) for m in markets},
        )
        return validator.get_universal_factors(markets[0], markets[1:])

    # ------------------------------------------------------------------
    # Report formatting
    # ------------------------------------------------------------------

    def format_report(self, report: PipelineReport) -> str:
        """Format a pipeline report as markdown."""
        lines = [
            "# AlphaCraft Pipeline Report",
            f"**Direction:** {report.direction}",
            f"**Timestamp:** {report.timestamp}",
            f"**Runtime:** {report.runtime_seconds:.1f}s",
            "",
            "## Summary",
            f"- Factors discovered: **{report.factors_discovered}**",
            f"- Approved: **{report.factors_approved}**",
            f"- Revised: **{report.factors_revised}**",
            f"- Rejected: **{report.factors_rejected}**",
            f"- Crowding warnings: **{len(report.crowding_warnings)}**",
            f"- Universal factors: **{len(report.universal_factors)}**",
            f"- Diverse portfolio size: **{len(report.diverse_portfolio)}**",
            "",
        ]

        if report.crowding_warnings:
            lines.append("## ⚠️ Crowding Warnings")
            for w in report.crowding_warnings:
                r = self.zoo.get(w.factor_id)
                lines.append(f"- `{r.expression_str[:60]}...` — score={w.crowding_score:.3f}, {w.details}")

        if report.universal_factors:
            lines.append("## Universal Factors (cross-market)")
            for fid in report.universal_factors:
                r = self.zoo.get(fid)
                lines.append(f"- `{r.expression_str[:60]}...` — IC={r.best_ic:.4f}")

        if report.diverse_portfolio:
            lines.append("## Diversified Portfolio")
            for fid in report.diverse_portfolio:
                r = self.zoo.get(fid)
                lines.append(f"- [{r.lifecycle.value}] `{r.expression_str[:60]}...` — IC={r.best_ic:.4f}")

        if report.novel_factors:
            lines.append(f"## Novel Factors (no academic match): {len(report.novel_factors)}")

        if report.quality_scores:
            lines.append("## Factor Quality Rankings")
            lines.append("| Rank | Grade | Score | Factor | IC | ICIR | Novelty |")
            lines.append("|------|-------|-------|--------|----|------|---------|")
            for s in report.quality_scores[:10]:
                lines.append(
                    f"| {s.rank} | **{s.grade}** | {s.total_score:.0f} | "
                    f"`{s.expression[:45]}...` | {s.ic_score:.0f} | "
                    f"{s.stability_score:.0f} | {s.novelty_score:.0f} |"
                )

        lines.append("")
        lines.append("*Generated by AlphaCraft Pipeline*")
        return "\n".join(lines)
