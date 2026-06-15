"""AlphaCraft CLI — Multi-agent factor mining and evaluation.

Usage:
    alphacraft mine --direction "Short-term reversal in A-shares"
    alphacraft debate --expression "rank(ts_delta(close, 5))"
    alphacraft zoo list
"""

import logging
import sys
from typing import Optional

import typer

from alphacraft.config import AlphaCraftConfig
from alphacraft.llm import create_llm
from alphacraft.memory.zoo import FactorZoo
from alphacraft.expression.parser import ExpressionParser
from alphacraft.foundry.loop import FoundryLoop
from alphacraft.parliament.agents import BullAgent, BearAgent, SpeakerAgent
from alphacraft.parliament.debate import DebateOrchestrator
from alphacraft.engine.backtest import BacktestEngine
from alphacraft.pipeline import AlphaCraftPipeline
from alphacraft.parliament.debate import DebateOrchestrator
from alphacraft.engine.backtest import BacktestEngine

app = typer.Typer(
    name="alphacraft",
    help="AlphaCraft — Multi-agent factor mining with adversarial review.",
    no_args_is_help=True,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("alphacraft")

# ---------------------------------------------------------------------------
# Shared setup
# ---------------------------------------------------------------------------

def _get_config() -> AlphaCraftConfig:
    return AlphaCraftConfig()


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


@app.command()
def mine(
    direction: str = typer.Option(
        ..., "--direction", "-d",
        help="Research direction, e.g. 'Short-term mean reversion in CSI 300'",
    ),
    iterations: int = typer.Option(
        5, "--iterations", "-n",
        help="Maximum foundry iterations",
    ),
    factors_per_iter: int = typer.Option(
        3, "--factors-per-iter", "-k",
        help="Max hypotheses per iteration",
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run",
        help="Run without LLM (test pipeline only)",
    ),
):
    """Run the Factor Foundry to mine alpha factors."""
    cfg = _get_config()
    cfg = AlphaCraftConfig(
        llm=cfg.llm,
        foundry=cfg.foundry.__class__(
            max_iterations=iterations,
            max_factors_per_iteration=factors_per_iter,
        ),
        zoo=cfg.zoo,
        backtest=cfg.backtest,
        output_dir=cfg.output_dir,
    )

    llm = create_llm(cfg.llm)
    zoo = FactorZoo(
        similarity_threshold=cfg.zoo.similarity_threshold,
        decay_warning_ic=cfg.zoo.decay_warning_ic,
        max_size=cfg.zoo.max_size,
    )
    engine = BacktestEngine(cfg.backtest)

    foundry = FoundryLoop(llm, zoo, cfg.foundry)
    discovered = foundry.run(direction, engine.evaluate_factor)

    typer.echo(f"\n{'='*60}")
    typer.echo(f"Foundry complete: {len(discovered)} factors registered")
    typer.echo(f"{'='*60}")
    for fid in discovered:
        record = zoo.get(fid)
        typer.echo(
            f"  [{fid}] {record.expression_str}\n"
            f"       IC={record.best_ic:.4f}  "
            f"Verdict={record.debate_verdict}  "
            f"Lifecycle={record.lifecycle.value}"
        )


@app.command()
def debate(
    expression: str = typer.Option(
        ..., "--expression", "-e",
        help="Factor expression to debate",
    ),
    rounds: int = typer.Option(
        3, "--rounds", "-r",
        help="Number of debate rounds",
    ),
):
    """Run the Factor Parliament to debate a factor's quality."""
    cfg = _get_config()
    llm = create_llm(cfg.llm)
    parser = ExpressionParser()

    # Validate expression
    try:
        parser.parse(expression)
    except ValueError as e:
        typer.echo(f"Error: Invalid expression — {e}", err=True)
        raise typer.Exit(code=1)

    # Run backtest for context
    engine = BacktestEngine(cfg.backtest)
    metrics = engine.evaluate_factor(expression)

    # Set up parliament
    bull = BullAgent(llm)
    bear = BearAgent(llm)
    speaker = SpeakerAgent(llm)

    orchestrator = DebateOrchestrator(bull, bear, speaker, max_rounds=rounds)
    transcript = orchestrator.debate(expression, metrics)
    verdict = orchestrator.synthesize(expression, transcript)

    # Output
    typer.echo(transcript)
    typer.echo(f"\n{'='*60}")
    typer.echo(
        f"VERDICT: {verdict.get('verdict', 'UNKNOWN')} "
        f"(confidence: {verdict.get('confidence', 0):.0%})"
    )
    typer.echo(f"Risk: {verdict.get('risk_rating', 'UNKNOWN')}")
    typer.echo(f"{'='*60}")
    if verdict.get("key_strengths"):
        typer.echo("Strengths:")
        for s in verdict["key_strengths"]:
            typer.echo(f"  + {s}")
    if verdict.get("key_weaknesses"):
        typer.echo("Weaknesses:")
        for w in verdict["key_weaknesses"]:
            typer.echo(f"  - {w}")
    if verdict.get("action_items"):
        typer.echo("Action items:")
        for a in verdict["action_items"]:
            typer.echo(f"  → {a}")


@app.command()
def zoo(
    action: str = typer.Argument("list", help="list | info <id> | stats"),
    factor_id: Optional[str] = typer.Argument(None, help="Factor ID for info"),
):
    """Inspect the factor zoo."""
    zoo_inst = FactorZoo()

    if action == "list":
        active = zoo_inst.get_active()
        typer.echo(f"Active factors: {len(active)} / {zoo_inst.size()}")
        for fid in active:
            r = zoo_inst.get(fid)
            typer.echo(
                f"  [{fid}] {r.expression_str[:60]}  "
                f"IC={r.best_ic:.4f}  {r.lifecycle.value}"
            )

    elif action == "info" and factor_id:
        try:
            r = zoo_inst.get(factor_id)
            typer.echo(f"ID: {r.id}")
            typer.echo(f"Expression: {r.expression_str}")
            typer.echo(f"Hypothesis: {r.hypothesis}")
            typer.echo(f"Lifecycle: {r.lifecycle.value}")
            typer.echo(f"Best IC: {r.best_ic:.4f}")
            typer.echo(f"Variables: {r.variables_used}")
            typer.echo(f"Complexity: {r.complexity} operators")
            typer.echo(f"Verdict: {r.debate_verdict or 'pending'}")
        except KeyError:
            typer.echo(f"Factor '{factor_id}' not found.", err=True)
            raise typer.Exit(code=1)

    elif action == "stats":
        active = [zoo_inst.get(fid) for fid in zoo_inst.get_active()]
        if not active:
            typer.echo("No active factors.")
            return
        ics = [r.best_ic for r in active]
        typer.echo(f"Active factors: {len(active)}")
        typer.echo(f"Mean best IC:  {sum(ics)/len(ics):.4f}")
        typer.echo(f"Max best IC:   {max(ics):.4f}")
        typer.echo(f"Min best IC:   {min(ics):.4f}")
        by_stage = {}
        for r in active:
            by_stage[r.lifecycle.value] = by_stage.get(r.lifecycle.value, 0) + 1
        typer.echo(f"By lifecycle:  {by_stage}")

    else:
        typer.echo("Usage: alphacraft zoo [list|info <id>|stats]", err=True)
        raise typer.Exit(code=1)


@app.command()
def benchmark():
    """Compare discovered factors against academic factor benchmarks."""
    cfg = AlphaCraftConfig()
    pipeline = AlphaCraftPipeline(cfg)
    pipeline.run(direction="Benchmark comparison", run_parliament=False)

    from alphacraft.benchmark import BenchmarkComparator, compute_quality_scores
    comparator = BenchmarkComparator(pipeline.zoo)
    scores = compute_quality_scores(pipeline.zoo, comparator=comparator)

    typer.echo("=" * 60)
    typer.echo("  Factor Quality Rankings (vs Academic Benchmarks)")
    typer.echo("=" * 60)
    typer.echo(f"{'Rank':<5} {'Grade':<6} {'Score':<7} {'Factor'}")
    typer.echo("-" * 60)
    for s in scores:
        typer.echo(f"{s.rank:<5} {s.grade:<6} {s.total_score:<7.0f} {s.expression[:55]}")
    typer.echo("-" * 60)

    novel = comparator.get_novel_factors()
    typer.echo(f"\nNovel factors (no academic match): {len(novel)}")

    # Show category breakdown
    results = comparator.compare_all()
    cats = {}
    for r in results:
        cats[r.category] = cats.get(r.category, 0) + 1
    typer.echo(f"Category distribution: {cats}")


@app.command()
def demo(
    direction: str = typer.Option(
        "Multi-factor alpha discovery across momentum, value, quality, and volatility",
        "--direction", "-d",
    ),
    cross_market: bool = typer.Option(False, "--cross-market", help="Run cross-market validation"),
):
    """Run the complete AlphaCraft pipeline end-to-end (no LLM required)."""
    typer.echo("=" * 60)
    typer.echo("  AlphaCraft Pipeline — Full Production Demo")
    typer.echo("=" * 60)

    cfg = AlphaCraftConfig()
    pipeline = AlphaCraftPipeline(cfg)

    typer.echo(f"\nDirection: {direction}\n")

    report = pipeline.run(
        direction=direction,
        run_parliament=False,  # skip LLM calls for demo
        run_cross_market=cross_market,
        cross_markets=["csi300", "csi500", "sp500"] if cross_market else None,
    )

    # Print report
    typer.echo(pipeline.format_report(report))

    # Show discovered factors
    typer.echo("\n" + "=" * 60)
    typer.echo("Discovered Factors")
    typer.echo("=" * 60)
    for fid in pipeline.zoo.get_active():
        r = pipeline.zoo.get(fid)
        typer.echo(
            f"  [{r.lifecycle.value:8s}] {r.expression_str[:70]}\n"
            f"              IC={r.best_ic:.4f}  IR={r.best_icir:.3f}  "
            f"Verdict={r.debate_verdict or 'pending':8s}"
        )

    typer.echo(f"\nPipeline complete in {report.runtime_seconds:.1f}s")


if __name__ == "__main__":
    app()
