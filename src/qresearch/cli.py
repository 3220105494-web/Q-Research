"""Q-Research CLI — Phase 1A data commands."""
from datetime import date
from pathlib import Path

import typer

from qresearch.data.catalog import DataCatalog, IngestRequest

app = typer.Typer(
    name="qresearch",
    help="Q-Research: Auditable Agentic Quant Research Platform",
    no_args_is_help=True,
)


@app.command()
def init(name: str = typer.Option("default", help="Project name")) -> None:
    """Initialize a new Q-Research project."""
    typer.echo(f"Q-Research project '{name}' initialized.")


@app.command()
def data(
    action: str = typer.Argument(..., help="ingest | validate | inspect | list"),
    source: str = typer.Option("synthetic", help="Data source adapter"),
    path: str = typer.Option("", help="Path to input file/dir"),
    market: str = typer.Option("CN", help="Market code"),
    frequency: str = typer.Option("1d", help="Data frequency"),
    start: str = typer.Option("2023-01-01", help="Start date"),
    end: str = typer.Option("2024-12-31", help="End date"),
    instruments: str = typer.Option("", help="Comma-separated instrument codes"),
    price_adjustment: str = typer.Option("raw", help="raw | qfq"),
    dataset_id: str = typer.Option("", help="Dataset ID for validate/inspect"),
    encoding: str = typer.Option("utf-8", help="File encoding for CSV"),
    seed: int = typer.Option(42, help="Random seed for synthetic data"),
) -> None:
    """Data management commands."""
    catalog = DataCatalog()

    # Register adapters
    from qresearch.data.adapters.local_csv import LocalCSVAdapter
    from qresearch.data.adapters.local_parquet import LocalParquetAdapter
    from qresearch.data.adapters.synthetic import SyntheticDataAdapter
    catalog.register("synthetic", SyntheticDataAdapter())
    catalog.register("local_csv", LocalCSVAdapter())
    catalog.register("local_parquet", LocalParquetAdapter())
    # baostock optional
    try:
        from qresearch.data.adapters.baostock import BaoStockAdapter
        catalog.register("baostock", BaoStockAdapter())
    except ImportError:
        pass

    if action == "ingest":
        req = IngestRequest(
            source=source, market=market, frequency=frequency,
            start=date.fromisoformat(start), end=date.fromisoformat(end),
            instruments=[i.strip() for i in instruments.split(",") if i.strip()],
            path=Path(path) if path else None, encoding=encoding,
            price_adjustment=price_adjustment,
            synthetic_config={"seed": seed},
        )
        manifest = catalog.ingest(req)
        typer.echo(f"Dataset ID:    {manifest.dataset_id}")
        typer.echo(f"Source:        {manifest.source}" + (" [SYNTHETIC]" if manifest.synthetic else ""))
        typer.echo(f"Rows:          {manifest.row_count}")
        typer.echo(f"Instruments:   {manifest.instrument_count}")
        typer.echo(f"Date range:    {manifest.start_date} to {manifest.end_date}")
        typer.echo(f"Content hash:  {manifest.dataset_hash}")
        typer.echo(f"Manifest hash: {manifest.manifest_hash}")
        typer.echo(f"Quality:       {'PASS' if manifest.quality_summary.get('passes') else 'FAIL'}")

    elif action == "validate":
        if not dataset_id:
            typer.echo("Error: --dataset-id required for validate", err=True)
            raise typer.Exit(1)
        report = catalog.validate(dataset_id)
        typer.echo(f"Dataset: {dataset_id}")
        typer.echo(f"  Passes: {report.get('passes', 'unknown')}")

    elif action == "inspect":
        if not dataset_id:
            typer.echo("Error: --dataset-id required for inspect", err=True)
            raise typer.Exit(1)
        from qresearch.data.query import MarketDataQueryService
        svc = MarketDataQueryService()
        info = svc.dataset_info(dataset_id)
        for k, v in info.items():
            typer.echo(f"  {k}: {v}")

    elif action == "list":
        from qresearch.data.query import MarketDataQueryService
        svc = MarketDataQueryService()
        datasets = svc.list_datasets()
        if datasets:
            for ds in datasets:
                typer.echo(f"  {ds}")
        else:
            typer.echo("  No datasets found")


@app.command()
def run(
    request: str = typer.Option(..., help="Path to research request YAML"),
    dataset: str = typer.Option("demo-v1", help="Dataset ID"),
) -> None:
    """Run a research experiment."""
    typer.echo(f"Running research: {request} on dataset {dataset}")


@app.command()
def factor(
    action: str = typer.Argument(..., help="parse | validate | evaluate | list | show"),
    expression: str = typer.Option("", help="Factor expression (canonical DSL)"),
    dataset_id: str = typer.Option("", help="Dataset ID for evaluation"),
    factor_hash: str = typer.Option("", help="Factor hash for show"),
) -> None:
    """Factor DSL commands."""
    if action == "parse":
        from qresearch.factors.dsl.canonicalizer import canonicalize
        from qresearch.factors.dsl.parser import FactorParser
        from qresearch.factors.hashing import compute_factor_hash
        parser = FactorParser()
        ast = parser.parse(expression)
        canonical = canonicalize(ast)
        fh = compute_factor_hash(ast)
        typer.echo(f"Original:  {expression}")
        typer.echo(f"Canonical: {canonical}")
        typer.echo(f"Hash:      {fh}")
        typer.echo(f"Fields:    {sorted({c.name for c in _walk_fields(ast)})}")
        typer.echo(f"Ops:       {_ops_used(ast)}")
        typer.echo(f"Nodes:     {ast.node_count()}, Depth: {ast.max_depth()}")
        if parser.warnings:
            for w in parser.warnings:
                typer.echo(f"Warning:   {w}")

    elif action == "validate":
        from qresearch.factors.dsl.validator import validate
        result = validate(expression)
        typer.echo("VALID" if result.valid else "INVALID")
        for e in result.errors: typer.echo(f"Error: {e}")
        for w in result.warnings: typer.echo(f"Warning: {w}")
        if result.valid:
            typer.echo(f"Canonical: {result.canonical}")
            typer.echo(f"Fields: {result.fields}")
            typer.echo(f"Operators: {result.operators}")

    elif action == "evaluate":
        if not dataset_id:
            typer.echo("Error: --dataset-id required", err=True); raise typer.Exit(1)
        from qresearch.factors.artifacts import FactorArtifact
        from qresearch.factors.dsl.canonicalizer import canonicalize
        from qresearch.factors.dsl.parser import FactorParser
        from qresearch.factors.evaluator import FactorEvaluator
        from qresearch.factors.hashing import compute_factor_hash
        parser = FactorParser()
        ast = parser.parse(expression)
        ev = FactorEvaluator()
        df = ev.evaluate(ast, dataset_id)
        fh = compute_factor_hash(ast)
        canon = canonicalize(ast)
        artifact = FactorArtifact(fh, dataset_id, expression, canon, df)
        artifact.save()
        typer.echo(f"Factor hash: {fh}")
        typer.echo(f"Dataset:     {dataset_id}")
        typer.echo(f"Rows:        {artifact.row_count}")
        typer.echo(f"Valid:       {artifact.valid_count}")
        typer.echo(f"Coverage:    {artifact.coverage:.2%}")

    elif action == "show":
        if not factor_hash:
            typer.echo("Error: --factor-hash required", err=True); raise typer.Exit(1)
        path = Path("data/artifacts") / f"{factor_hash}.meta.json"
        if path.exists():
            import json
            with open(path, encoding="utf-8") as f:
                meta = json.load(f)
            for k, v in meta.items():
                typer.echo(f"  {k}: {v}")
        else:
            typer.echo(f"No artifact found for {factor_hash}")

    elif action == "list":
        from qresearch.factors.registry import FactorRegistry
        reg = FactorRegistry()
        for r in reg.list_all():
            typer.echo(f"  {r.factor_hash} [{r.status}] {r.canonical[:60]}")

    elif action == "label":
        if not dataset_id:
            typer.echo("Error: --dataset-id required", err=True); raise typer.Exit(1)
        hp = int(typer.prompt("Holding period", default="5"))
        lag = int(typer.prompt("Execution lag", default="1"))
        from qresearch.evaluation.labels import compute_labels, compute_label_hash, ForwardLabelConfig
        cfg = ForwardLabelConfig(holding_period_days=hp, execution_lag_days=lag)
        df = compute_labels(dataset_id, cfg)
        lh = compute_label_hash(cfg, dataset_id)
        valid = df["label_valid"].sum()
        typer.echo(f"Label hash:   {lh}")
        typer.echo(f"Dataset:      {dataset_id}")
        typer.echo(f"Holding:      {hp}d, Lag: {lag}d")
        typer.echo(f"Rows:         {len(df)}")
        typer.echo(f"Valid:        {valid}")
        typer.echo(f"Coverage:     {valid/max(len(df),1):.2%}")
        typer.echo("Research diagnostics only — Not a trading backtest")

    elif action == "assess":
        if not factor_hash:
            typer.echo("Error: --factor-hash required", err=True); raise typer.Exit(1)
        hp = int(typer.prompt("Holding period", default="5"))
        from pathlib import Path
        fp = Path("data/artifacts") / f"{factor_hash}.parquet"
        if not fp.exists():
            typer.echo(f"No factor artifact: {factor_hash}"); raise typer.Exit(1)
        import pandas as pd
        factor_df = pd.read_parquet(fp)
        from qresearch.evaluation.labels import compute_labels, ForwardLabelConfig
        from qresearch.evaluation.alignment import align
        from qresearch.evaluation.daily_ic import compute_daily_ic, summarize_ic
        from qresearch.evaluation.quantiles import compute_quantile_returns, compute_quantile_summary
        from qresearch.evaluation.turnover import compute_rank_turnover
        cfg = ForwardLabelConfig(holding_period_days=hp)
        labels = compute_labels(dataset_id or "golden_test_ds", cfg)
        merged = align(factor_df, labels)
        daily = compute_daily_ic(merged, min_assets=3)
        pearson = summarize_ic(daily, "pearson_ic")
        rank = summarize_ic(daily, "rank_ic")
        qdf = compute_quantile_returns(merged, n_quantiles=5, min_assets=3)
        qs = compute_quantile_summary(qdf)
        to = compute_rank_turnover(factor_df, min_common=3)
        typer.echo(f"Factor hash: {factor_hash}")
        typer.echo(f"Mean IC:     {pearson.get('mean','N/A')}")
        typer.echo(f"Mean RankIC: {rank.get('mean','N/A')}")
        typer.echo(f"ICIR:        {pearson.get('icir_annualized','N/A')}")
        typer.echo(f"High-Low:    {qs.get('high_minus_low','N/A')}")
        if len(to) > 0:
            typer.echo(f"Turnover:    {to['rank_turnover'].mean():.4f}")
        typer.echo("Research diagnostics only — Not a trading backtest")

    elif action == "decay":
        if not factor_hash:
            typer.echo("Error: --factor-hash required", err=True); raise typer.Exit(1)
        from pathlib import Path
        fp = Path("data/artifacts") / f"{factor_hash}.parquet"
        if not fp.exists():
            typer.echo(f"No factor artifact: {factor_hash}"); raise typer.Exit(1)
        import pandas as pd
        factor_df = pd.read_parquet(fp)
        from qresearch.evaluation.decay import compute_decay
        df = compute_decay(factor_df, dataset_id or "golden_test_ds", dataset_id or "demo")
        typer.echo(df.to_string(index=False))
        typer.echo("Research diagnostics only — Not a trading backtest")


@app.command()
def portfolio(
    action: str = typer.Argument(..., help="plan | show | cohorts | weights"),
    factor_run_id: str = typer.Option("", help="Factor run ID"),
    plan_id: str = typer.Option("", help="Plan ID"),
    dataset_id: str = typer.Option("", help="Dataset ID"),
    selection_mode: str = typer.Option("percentage", help="fixed_count | percentage"),
    top_k_pct: float = typer.Option(0.20, help="Top K percentage"),
    direction: str = typer.Option("positive", help="positive | negative"),
    holding_period: int = typer.Option(5, help="Holding period in days"),
    execution_lag: int = typer.Option(1, help="Execution lag in days"),
) -> None:
    """Portfolio planning commands."""
    if action == "plan":
        if not factor_run_id or not dataset_id:
            typer.echo("Error: --factor-run-id and --dataset-id required", err=True); raise typer.Exit(1)
        import pandas as pd; from pathlib import Path
        fp = Path("data/artifacts") / f"{factor_run_id}.parquet"
        if not fp.exists():
            typer.echo(f"Factor artifact not found: {factor_run_id}"); raise typer.Exit(1)
        factor_df = pd.read_parquet(fp)
        from qresearch.data.query import MarketDataQueryService
        from qresearch.portfolio.models import PortfolioConfig, SelectionMode
        from qresearch.portfolio.calendar import TradingCalendar
        from qresearch.portfolio.eligibility import check_eligibility
        from qresearch.portfolio.ranking import rank_by_factor
        from qresearch.portfolio.selection import select_topk
        from qresearch.portfolio.cohorts import build_cohorts
        from qresearch.portfolio.planner import build_target_weights, make_plan_id, compute_ramp_up_exposure
        cfg = PortfolioConfig(
            selection_mode=SelectionMode(selection_mode), top_k_pct=top_k_pct,
            expected_direction=direction, holding_period_days=holding_period, execution_lag_days=execution_lag,
        )
        svc = MarketDataQueryService()
        cal = TradingCalendar(svc.load(dataset_id, columns=["datetime"])["datetime"])
        elig = check_eligibility(factor_df, min_assets=cfg.min_assets_at_signal)
        ranked = rank_by_factor(elig, direction=cfg.expected_direction)
        selected = select_topk(ranked, cfg)
        records, _ = build_cohorts(selected, cfg, cal, factor_run_id, "demo")
        pid = make_plan_id(factor_run_id, "demo")
        plan_df = build_target_weights(selected, records, cfg, factor_run_id, "demo", dataset_id, pid)
        ramp = compute_ramp_up_exposure(plan_df, cfg)
        typer.echo(f"Plan ID:       {pid}")
        typer.echo(f"Factor run ID: {factor_run_id}")
        typer.echo(f"Holding:       {holding_period}d, Lag: {execution_lag}d")
        typer.echo(f"Planned cohorts: {len(records)}")
        typer.echo(f"Max exposure:  {ramp['max_exposure']}")
        typer.echo("Portfolio plan only — Orders have not been executed")
        typer.echo("No transaction costs, slippage, or performance metrics")
    elif action == "show":
        typer.echo(f"Plan: {plan_id or 'N/A'}")
    elif action == "cohorts":
        typer.echo(f"Cohorts for plan: {plan_id or 'N/A'}")
    elif action == "weights":
        typer.echo(f"Weights for plan: {plan_id or 'N/A'}")


@app.command()
def validation(
    action: str = typer.Argument(..., help="plan | run | show | folds | oos"),
    dataset_id: str = typer.Option("", help="Dataset ID"),
    train_sessions: int = typer.Option(252, help="Train sessions"),
    validation_sessions: int = typer.Option(63, help="Validation sessions"),
    test_sessions: int = typer.Option(63, help="Test sessions"),
    step_sessions: int = typer.Option(63, help="Step sessions"),
    mode: str = typer.Option("expanding", help="expanding | rolling"),
) -> None:
    """Walk-forward validation commands."""
    if action == "plan":
        from qresearch.data.query import MarketDataQueryService
        from qresearch.validation.models import WalkForwardConfig, WFMode
        from qresearch.validation.calendar_split import generate_folds
        svc = MarketDataQueryService()
        df = svc.load(dataset_id, columns=["datetime"])
        cfg = WalkForwardConfig(
            mode=WFMode(mode), train_sessions=train_sessions,
            validation_sessions=validation_sessions, test_sessions=test_sessions,
            step_sessions=step_sessions,
        )
        folds = generate_folds(df["datetime"], cfg)
        typer.echo(f"Fold count: {len(folds)}")
        for f in folds:
            typer.echo(f"Fold {f.fold_id}: Train [{f.train_start},{f.train_end}] "
                       f"Val [{f.validation_start},{f.validation_end}] "
                       f"Test [{f.test_start},{f.test_end}]")
        typer.echo("Out-of-sample research evaluation — Not live-trading")
    elif action == "run":
        typer.echo(f"Running walk-forward on {dataset_id}")
    elif action == "show":
        typer.echo(f"Walk-forward results")
    elif action == "folds":
        typer.echo(f"Fold details")
    elif action == "oos":
        typer.echo(f"OOS performance")


def _walk_fields(node):
    from qresearch.factors.dsl.ast import FieldNode
    acc = []
    if isinstance(node, FieldNode): acc.append(node)
    for c in node.children(): acc.extend(_walk_fields(c))
    return acc


def _ops_used(node):
    from qresearch.factors.dsl.ast import FieldNode, NumberNode
    if isinstance(node, (FieldNode, NumberNode)): return []
    ops = [getattr(node, 'op', type(node).__name__)]
    for c in node.children(): ops.extend(_ops_used(c))
    return sorted(set(ops))


@app.command()
def report(build: str = typer.Option(..., help="Run ID to build report for")) -> None:
    """Build research report."""
    typer.echo(f"Building report for run {build}")


if __name__ == "__main__":
    app()
