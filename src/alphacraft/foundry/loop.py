import logging
from typing import Callable

from langchain_core.language_models import BaseChatModel

from alphacraft.config import FoundryConfig
from alphacraft.expression.parser import ExpressionParser
from alphacraft.memory.zoo import FactorZoo
from .agents import IdeaAgent, FactorAgent, EvalAgent

logger = logging.getLogger(__name__)

# After how many iterations to wire REVISE instructions back
MAX_REVISE_ATTEMPTS = 2


class FoundryLoop:
    """Orchestrates the LLM factor mining cycle: Idea → Factor → Eval.

    Each iteration:
    1. IdeaAgent generates hypotheses from the research direction
    2. FactorAgent constructs concrete factor expressions (with neutralization)
    3. Each expression is parsed, validated, backtested (IS + OOS)
    4. Spanning test checks redundancy against active zoo factors
    5. EvalAgent grades results (APPROVE / REVISE / REJECT)
    6. REVISE factors get one re-construction attempt with action_items
    7. Surviving factors are registered in the zoo
    """

    def __init__(
        self,
        llm: BaseChatModel,
        zoo: FactorZoo,
        cfg: FoundryConfig,
        idea_agent: IdeaAgent | None = None,
        factor_agent: FactorAgent | None = None,
        eval_agent: EvalAgent | None = None,
    ):
        self.idea_agent = idea_agent or IdeaAgent(llm)
        self.factor_agent = factor_agent or FactorAgent(llm)
        self.eval_agent = eval_agent or EvalAgent(llm)
        self.parser = ExpressionParser()
        self.zoo = zoo
        self.cfg = cfg

    def run(
        self,
        direction: str,
        backtest_fn: Callable[[str], dict],
    ) -> list[str]:
        """Run the full foundry loop.

        Parameters
        ----------
        direction: str
            Research direction, e.g. "Short-term mean reversion in A-shares".
        backtest_fn: Callable
            Function that takes an expression string, performs IS and OOS
            backtesting, and returns a dict with:
            ic, icir, sharpe, rank_ic, max_drawdown, turnover,
            oos_ic, oos_icir, oos_sharpe (OOS optional).

        Returns
        -------
        list[str]
            IDs of all factors registered during this run.
        """
        discovered: list[str] = []
        history: list[str] = []

        for iteration in range(self.cfg.max_iterations):
            logger.info("Foundry iteration %d/%d", iteration + 1, self.cfg.max_iterations)

            # Step 1: Generate hypotheses
            hypotheses = self.idea_agent.generate(direction, history, n=3)
            if not hypotheses:
                logger.warning("No hypotheses generated — stopping")
                break
            history.append(f"Iter {iteration + 1}: {len(hypotheses)} hypotheses")

            for hyp in hypotheses[: self.cfg.max_factors_per_iteration]:
                self._process_hypothesis(hyp, discovered, history, backtest_fn)

        return discovered

    def _process_hypothesis(
        self,
        hyp: dict,
        discovered: list[str],
        history: list[str],
        backtest_fn: Callable[[str], dict],
    ) -> None:
        """Process one hypothesis: construct → validate → backtest → evaluate.

        Supports one round of REVISE re-construction.
        """
        # Gather known factors from the entire active zoo (not just current run)
        active_exprs = [
            self.zoo.get(fid).expression_str
            for fid in self.zoo.get_active()
        ]
        known = list(dict.fromkeys(active_exprs[-30:] + [
            self.zoo.get(fid).expression_str for fid in discovered[-10:]
        ]))

        for revise_round in range(MAX_REVISE_ATTEMPTS + 1):
            revise_instructions = ""
            if revise_round > 0 and hyp.get("_revise_instructions"):
                revise_instructions = hyp["_revise_instructions"]

            factor_specs = self.factor_agent.construct(
                hyp, known, revise_instructions=revise_instructions,
            )
            if not factor_specs:
                return

            for spec in factor_specs:
                expr_str = spec.get("expression", "").strip()
                if not expr_str:
                    continue

                try:
                    # Step 1: Validate expression
                    expr = self.parser.parse(expr_str)
                except ValueError as e:
                    logger.warning("Invalid expression '%s': %s", expr_str, e)
                    continue

                try:
                    # Step 2: Backtest (IS + OOS)
                    bt = backtest_fn(expr_str)
                    is_ic = bt.get("ic", 0.0)
                    oos_ic = bt.get("oos_ic", is_ic)

                    # Step 3: Spanning test — check correlation with active zoo factors
                    spanning_pass = True
                    spanning_warning = ""
                    similar = self.zoo.find_similar_by_topology(expr, threshold=5)
                    if similar:
                        spanning_warning = f"Topology-similar to factors: {', '.join(similar[:5])}"
                        if len(similar) >= 3:
                            spanning_pass = False

                    # Step 4: LLM evaluation with IS/OOS comparison
                    is_summary = (
                        f"IC={bt.get('ic', 0):.4f}, ICIR={bt.get('icir', 0):.3f}, "
                        f"Sharpe={bt.get('sharpe', 0):.3f}, RankIC={bt.get('rank_ic', 0):.4f}, "
                        f"MaxDD={bt.get('max_drawdown', 0):.3f}, Turnover={bt.get('turnover', 0):.3f}"
                    )
                    oos_summary = ""
                    if "oos_ic" in bt:
                        oos_summary = (
                            f"OOS_IC={bt['oos_ic']:.4f}, OOS_ICIR={bt.get('oos_icir', 0):.3f}, "
                            f"OOS_Sharpe={bt.get('oos_sharpe', 0):.3f}"
                        )

                    verdict = self.eval_agent.evaluate(expr_str, is_summary, oos_summary)

                    if not spanning_pass and verdict.get("verdict") == "APPROVE":
                        logger.info("Spanning override: APPROVE→REVISE for %s (%s)", expr_str, spanning_warning)
                        verdict["verdict"] = "REVISE"
                        verdict["weaknesses"].append(f"Spanning test: {spanning_warning}")
                        verdict["improvement_suggestions"] = (
                            verdict.get("improvement_suggestions", "")
                            + " Reduce correlation with existing factors by changing "
                              "variable or lookback window."
                        )

                    # Step 5: Handle REVISE — re-construct with instructions
                    if verdict.get("verdict") == "REVISE" and revise_round < MAX_REVISE_ATTEMPTS:
                        hyp["_revise_instructions"] = verdict.get("improvement_suggestions", "")
                        logger.info("REVISE round %d for hypothesis '%s': %s",
                                    revise_round + 1, hyp.get("name", "?"),
                                    hyp["_revise_instructions"][:100])
                        break  # breaks factor_specs loop, retries hypothesis

                    # Step 6: Register in zoo (ONLY after successful backtest + eval)
                    fid = self.zoo.register(expr, hypothesis=hyp.get("hypothesis", ""))
                    if fid in discovered:
                        continue

                    self.zoo.update_performance(
                        fid,
                        ic=bt.get("ic", 0.0),
                        icir=bt.get("icir", 0.0),
                        sharpe=bt.get("sharpe", 0.0),
                        rank_ic=bt.get("rank_ic", 0.0),
                    )
                    record = self.zoo.get(fid)
                    record.debate_verdict = verdict.get("verdict", "REJECT")
                    discovered.append(fid)

                    logger.info(
                        "Factor %s: %s → IS_IC=%.4f OOS_IC=%.4f | %s (%.0f%%)",
                        fid, expr_str, is_ic, oos_ic,
                        verdict.get("verdict", "?"),
                        verdict.get("confidence", 0) * 100,
                    )

                except Exception as e:
                    logger.warning("Backtest/eval failed for '%s': %s", expr_str, e)
                    continue
