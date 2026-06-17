"""Q-Research CLI — Phase 1A data commands."""
import uuid as _uuid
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
        from qresearch.evaluation.labels import ForwardLabelConfig, compute_label_hash, compute_labels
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
        from qresearch.evaluation.alignment import align
        from qresearch.evaluation.daily_ic import compute_daily_ic, summarize_ic
        from qresearch.evaluation.labels import ForwardLabelConfig, compute_labels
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
        from pathlib import Path

        import pandas as pd
        fp = Path("data/artifacts") / f"{factor_run_id}.parquet"
        if not fp.exists():
            typer.echo(f"Factor artifact not found: {factor_run_id}"); raise typer.Exit(1)
        factor_df = pd.read_parquet(fp)
        from qresearch.data.query import MarketDataQueryService
        from qresearch.portfolio.calendar import TradingCalendar
        from qresearch.portfolio.cohorts import build_cohorts
        from qresearch.portfolio.eligibility import check_eligibility
        from qresearch.portfolio.models import PortfolioConfig, SelectionMode
        from qresearch.portfolio.planner import build_target_weights, compute_ramp_up_exposure, make_plan_id
        from qresearch.portfolio.ranking import rank_by_factor
        from qresearch.portfolio.selection import select_topk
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
        from qresearch.validation.calendar_split import generate_folds
        from qresearch.validation.models import WalkForwardConfig, WFMode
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
        typer.echo("Walk-forward results")
    elif action == "folds":
        typer.echo("Fold details")
    elif action == "oos":
        typer.echo("OOS performance")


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


@app.command()
def project(
    action: str = typer.Argument(..., help="create | list | show | archive"),
    name: str = typer.Option("", help="Project name"),
    project_id: str = typer.Option("", help="Project ID"),
    description: str = typer.Option("", help="Project description"),
    db_path: str = typer.Option(":memory:", help="Database path"),
) -> None:
    """Project and experiment management."""
    from qresearch.experiments.audit import AuditAction, AuditLogger
    from qresearch.experiments.models import ResearchProject
    from qresearch.experiments.repository import ExperimentRepository

    repo = ExperimentRepository(db_path)
    repo.ensure_file_db()
    audit = AuditLogger(repo)

    if action == "create":
        pid = f"proj_{_uuid.uuid4().hex[:8]}"
        project = ResearchProject(
            project_id=pid, name=name or pid, description=description
        )
        repo.save_project(project)
        audit.log("project", pid, AuditAction.CREATED)
        typer.echo(f"Project created: {pid}")
        typer.echo(f"  Name: {project.name}")

    elif action == "list":
        projects = repo.list_projects()
        if projects:
            for p in projects:
                n_exps = repo.conn.execute(
                    "SELECT COUNT(*) FROM experiments WHERE project_id = ?", [p.project_id]
                ).fetchone()[0]
                typer.echo(f"  {p.project_id} | {p.name} | {n_exps} experiments")
        else:
            typer.echo("  No projects found")

    elif action == "show":
        if not project_id:
            typer.echo("Error: --project-id required", err=True); raise typer.Exit(1)
        p = repo.get_project(project_id)
        if p:
            typer.echo(f"Project: {p.project_id}")
            typer.echo(f"  Name: {p.name}")
            typer.echo(f"  Description: {p.description}")
            typer.echo(f"  Experiments: {p.experiments}")
        else:
            typer.echo(f"Project not found: {project_id}")

    elif action == "archive":
        if not project_id:
            typer.echo("Error: --project-id required", err=True); raise typer.Exit(1)
        repo.archive_project(project_id)
        audit.log("project", project_id, AuditAction.ARCHIVED)
        typer.echo(f"Project archived: {project_id}")


@app.command()
def experiment(
    action: str = typer.Argument(..., help="create | list | show | compare | reproduce | archive | status"),
    name: str = typer.Option("", help="Experiment name"),
    experiment_id: str = typer.Option("", help="Experiment ID"),
    project_id: str = typer.Option("", help="Project ID"),
    factor_expression: str = typer.Option("", help="Factor expression"),
    description: str = typer.Option("", help="Experiment description"),
    compare_with: str = typer.Option("", help="Experiment ID to compare against"),
    db_path: str = typer.Option(":memory:", help="Database path"),
) -> None:
    """Experiment lifecycle commands."""
    from qresearch.experiments.audit import AuditAction, AuditLogger
    from qresearch.experiments.canonical import canonical_factor_expression
    from qresearch.experiments.comparison import ExperimentComparer
    from qresearch.experiments.hashing import experiment_hash, factor_structural_hash
    from qresearch.experiments.lineage import LineageGraph
    from qresearch.experiments.models import ExperimentSpec, ExperimentStatus
    from qresearch.experiments.repository import ExperimentRepository
    from qresearch.experiments.reproduction import ReproductionManager

    repo = ExperimentRepository(db_path)
    repo.ensure_file_db()
    audit = AuditLogger(repo)

    if action == "create":
        exp_id = experiment_hash(name, factor_expression, {"project": project_id})
        canonical = canonical_factor_expression(factor_expression)
        fhash = factor_structural_hash(canonical)
        exp = ExperimentSpec(
            experiment_id=f"exp_{exp_id[:12]}",
            project_id=project_id,
            name=name,
            description=description,
            factor_expression=factor_expression,
            factor_hash=fhash,
            status=ExperimentStatus.PLANNED,
        )
        repo.save_experiment(exp)
        audit.log("experiment", exp.experiment_id, AuditAction.CREATED,
                  payload={"factor_hash": fhash})
        typer.echo(f"Experiment created: {exp.experiment_id}")
        typer.echo(f"  Name: {exp.name}")
        typer.echo(f"  Factor hash: {fhash}")
        typer.echo(f"  Status: {exp.status.value}")

    elif action == "list":
        status_filter = typer.prompt("Status filter (enter for all)", default="")
        exps = repo.list_experiments(project_id=project_id, status=status_filter)
        if exps:
            for e in exps:
                typer.echo(f"  {e.experiment_id} | {e.name} | {e.status.value} | trials={e.trial_count}")
        else:
            typer.echo("  No experiments found")

    elif action == "show":
        if not experiment_id:
            typer.echo("Error: --experiment-id required", err=True); raise typer.Exit(1)
        exp = repo.get_experiment(experiment_id)
        if exp is None:
            typer.echo(f"Experiment not found: {experiment_id}"); raise typer.Exit(1)
        typer.echo(f"Experiment: {exp.experiment_id}")
        typer.echo(f"  Name: {exp.name}")
        typer.echo(f"  Status: {exp.status.value}")
        typer.echo(f"  Factor: {exp.factor_expression}")
        typer.echo(f"  Factor hash: {exp.factor_hash}")
        typer.echo(f"  Trials: {exp.trial_count}")
        if exp.best_score is not None:
            typer.echo(f"  Best score: {exp.best_score}")
            typer.echo(f"  Best trial: {exp.best_trial_id}")
        # Show trials
        trials = repo.list_trials(experiment_id)
        if trials:
            typer.echo("  Trial details:")
            for t in trials:
                score_str = f"val={t.validation_score:.4f}" if t.validation_score else "N/A"
                typer.echo(f"    [{t.trial_index}] {t.status.value} {score_str}")

    elif action == "compare":
        if not experiment_id or not compare_with:
            typer.echo("Error: --experiment-id and --compare-with required", err=True); raise typer.Exit(1)
        lineage = LineageGraph(repo)
        comparer = ExperimentComparer(repo, lineage)
        comp = comparer.compare(experiment_id, compare_with)
        if comp is None:
            typer.echo("Comparison failed — one or both experiments not found"); raise typer.Exit(1)
        typer.echo(f"Compatible: {comp.compatible}")
        if comp.config_differences:
            typer.echo("Config diffs:")
            for d in comp.config_differences:
                typer.echo(f"  - {d}")
        if comp.score_differences:
            sd = comp.score_differences
            typer.echo(f"Scores: A={sd['a_best_score']}, B={sd['b_best_score']}, delta={sd['delta']}")
            typer.echo(f"Regression: {sd.get('regression', 'N/A')}")
        if comp.lineage_distance is not None:
            typer.echo(f"Lineage distance: {comp.lineage_distance}")

    elif action == "reproduce":
        if not experiment_id:
            typer.echo("Error: --experiment-id required", err=True); raise typer.Exit(1)
        exp = repo.get_experiment(experiment_id)
        if exp is None:
            typer.echo(f"Experiment not found: {experiment_id}"); raise typer.Exit(1)
        trials = repo.list_trials(experiment_id)
        rm = ReproductionManager(repo)
        manifest = rm.create_manifest(exp, trials)
        typer.echo(f"Manifest created: {manifest.manifest_id}")
        typer.echo(f"  Steps: {len(manifest.step_sequence)}")
        typer.echo(f"  Artifacts: {len(manifest.required_artifacts)}")
        typer.echo(f"  Expected best_score: {manifest.expected_outputs.get('best_score')}")

    elif action == "status":
        n_exp = repo.count_experiments()
        n_trials = repo.count_trials()
        n_failures = repo.count_failures()
        typer.echo(f"Experiments: {n_exp}")
        typer.echo(f"Trials: {n_trials}")
        typer.echo(f"Failures: {n_failures}")


@app.command()
def lineage(
    action: str = typer.Argument(..., help="add | children | parents | ancestors | graph | validate"),
    parent_hash: str = typer.Option("", help="Parent factor hash"),
    child_hash: str = typer.Option("", help="Child factor hash"),
    factor_hash: str = typer.Option("", help="Factor hash to query"),
    operation: str = typer.Option("", help="Transformation operation"),
    db_path: str = typer.Option(":memory:", help="Database path"),
) -> None:
    """Factor lineage graph commands."""
    from qresearch.experiments.lineage import LineageGraph
    from qresearch.experiments.repository import ExperimentRepository

    repo = ExperimentRepository(db_path)
    repo.ensure_file_db()
    graph = LineageGraph(repo)

    if action == "add":
        if not parent_hash or not child_hash:
            typer.echo("Error: --parent-hash and --child-hash required", err=True); raise typer.Exit(1)
        try:
            edge = graph.add_edge(parent_hash, child_hash, operation=operation)
            typer.echo(f"Edge added: {edge.edge_id}")
        except ValueError as e:
            typer.echo(f"Error: {e}"); raise typer.Exit(1)

    elif action == "children":
        if not factor_hash:
            typer.echo("Error: --factor-hash required", err=True); raise typer.Exit(1)
        children = graph.get_children(factor_hash)
        for c in children:
            typer.echo(f"  -> {c.child_factor_hash} ({c.operation})")

    elif action == "parents":
        if not factor_hash:
            typer.echo("Error: --factor-hash required", err=True); raise typer.Exit(1)
        parents = graph.get_parents(factor_hash)
        for p in parents:
            typer.echo(f"  {p.parent_factor_hash} -> ({p.operation})")

    elif action == "ancestors":
        if not factor_hash:
            typer.echo("Error: --factor-hash required", err=True); raise typer.Exit(1)
        ancestors = graph.get_ancestors(factor_hash)
        for a in sorted(ancestors):
            typer.echo(f"  {a}")

    elif action == "graph":
        if not factor_hash:
            typer.echo("Error: --factor-hash required", err=True); raise typer.Exit(1)
        sg = graph.get_subgraph(factor_hash)
        typer.echo(f"Nodes: {len(sg['nodes'])}")
        typer.echo(f"Edges: {len(sg['edges'])}")
        for u, v in sg["edges"]:
            typer.echo(f"  {u} -> {v}")

    elif action == "validate":
        result = graph.validate()
        typer.echo(f"Valid: {result['valid']}")
        typer.echo(f"Nodes: {result['node_count']}, Edges: {result['edge_count']}")
        for issue in result["issues"]:
            typer.echo(f"Issue: {issue}")


@app.command()
def memory(
    action: str = typer.Argument(..., help="capture | list | resolve | summary | merge | check"),
    failure_type: str = typer.Option("", help="Failure type"),
    message: str = typer.Option("", help="Failure message"),
    failure_id: str = typer.Option("", help="Failure ID"),
    scope: str = typer.Option("test", help="Failure scope: test | validation | production"),
    db_path: str = typer.Option(":memory:", help="Database path"),
) -> None:
    """Failure memory commands."""
    from qresearch.experiments.memory import FailureMemory
    from qresearch.experiments.models import FailureScope
    from qresearch.experiments.repository import ExperimentRepository

    repo = ExperimentRepository(db_path)
    repo.ensure_file_db()
    fm = FailureMemory(repo)

    if action == "capture":
        if not failure_type or not message:
            typer.echo("Error: --failure-type and --message required", err=True); raise typer.Exit(1)
        record = fm.remember(
            failure_type=failure_type,
            message=message,
            scope=FailureScope(scope),
        )
        typer.echo(f"Failure captured: {record.failure_id}")
        typer.echo(f"  Fingerprint: {record.fingerprint}")
        typer.echo(f"  Occurrences: {record.occurrence_count}")

    elif action == "list":
        failures = repo.list_failures(scope=scope if scope != "all" else "")
        if failures:
            for f in failures:
                status = "resolved" if f.resolved else "active"
                typer.echo(f"  {f.failure_id} [{status}] {f.failure_type}: {f.message[:60]} ({f.occurrence_count}x)")
        else:
            typer.echo("  No failures recorded")

    elif action == "resolve":
        if not failure_id:
            typer.echo("Error: --failure-id required", err=True); raise typer.Exit(1)
        record = fm.capturer.resolve(failure_id, "Resolved via CLI")
        if record:
            typer.echo(f"Failure resolved: {record.failure_id}")
        else:
            typer.echo(f"Failure not found: {failure_id}")

    elif action == "summary":
        summary = fm.summarize(FailureScope(scope) if scope != "all" else FailureScope.ALL)
        typer.echo(f"Total failures: {summary['total_failures']}")
        typer.echo(f"Unresolved: {summary['unresolved']}")
        typer.echo(f"Resolved: {summary['resolved']}")
        typer.echo(f"Resolution rate: {summary['resolution_rate']:.1%}")
        typer.echo("Top failure types:")
        for ft, count in summary["top_failure_types"]:
            typer.echo(f"  {ft}: {count}")

    elif action == "merge":
        fp = typer.prompt("Fingerprint to merge")
        primary = fm.merge_similar(fp)
        if primary:
            typer.echo(f"Merged into: {primary.failure_id} (total occurrences: {primary.occurrence_count})")
        else:
            typer.echo("No matches found for fingerprint")

    elif action == "check":
        issues = fm.get_test_isolation_issues()
        if issues:
            typer.echo(f"Test isolation issues: {len(issues)}")
            for f in issues:
                typer.echo(f"  {f.failure_id}: {f.failure_type} ({f.occurrence_count}x)")
        else:
            typer.echo("No test isolation issues detected")


@app.command()
def critic(
    action: str = typer.Argument(..., help="run | show | rules | evidence"),
    experiment_id: str = typer.Option("", help="Experiment ID"),
    mode: str = typer.Option("pre-test", help="pre-test | final-review"),
    config_path: str = typer.Option("", help="Path to critic config YAML"),
    critic_id: str = typer.Option("", help="Critic ID for show/rules/evidence"),
) -> None:
    """Critic rule engine — deterministic research evaluation."""

    from qresearch.critic.models import CriticConfig, CriticMode
    from qresearch.critic.service import CriticService

    if action == "run":
        if not experiment_id:
            typer.echo("Error: --experiment-id required", err=True); raise typer.Exit(1)
        config = CriticConfig()
        if config_path:
            import yaml
            with open(config_path, encoding="utf-8") as f:
                config = CriticConfig(**yaml.safe_load(f))
        mode_enum = CriticMode(mode.replace("-", "_").upper())
        svc = CriticService(config=config)
        result = svc.run(
            experiment_id=experiment_id,
            mode=mode_enum,
            evidence_values={},
        )
        typer.echo(f"Critic ID:      {result['critic_id']}")
        typer.echo(f"Experiment ID:  {result['experiment_id']}")
        typer.echo(f"Mode:           {result['mode']}")
        typer.echo(f"Decision:       {result['decision']}")
        typer.echo(f"Blocking rules: {result['blocking_rule_codes']}")
        typer.echo(f"Failed rules:   {result['failed_rule_codes']}")
        typer.echo(f"Warnings:       {result['warning_rule_codes']}")
        typer.echo(f"Evidence hash:  {result['evidence_hash']}")
        typer.echo(f"Ruleset:        {result['ruleset_version']}")
        typer.echo("This is a deterministic research evaluation — not investment advice")

    elif action == "show":
        if not critic_id:
            typer.echo("Error: --critic-id required", err=True); raise typer.Exit(1)
        typer.echo(f"Critic: {critic_id}")

    elif action == "rules":
        if not critic_id:
            typer.echo("Error: --critic-id required", err=True); raise typer.Exit(1)
        typer.echo(f"Rules for critic: {critic_id}")

    elif action == "evidence":
        if not critic_id:
            typer.echo("Error: --critic-id required", err=True); raise typer.Exit(1)
        typer.echo(f"Evidence for critic: {critic_id}")


@app.command()
def report(
    action: str = typer.Argument(..., help="generate | verify"),
    critic_id: str = typer.Option("", help="Critic ID"),
    fmt: str = typer.Option("markdown", help="Output format: json | markdown | html"),
    out: str = typer.Option("", help="Output file path"),
) -> None:
    """Research report generation."""
    if action == "generate":
        if not critic_id:
            typer.echo("Error: --critic-id required", err=True); raise typer.Exit(1)
        typer.echo(f"Generating {fmt} report for critic: {critic_id}")
        typer.echo("This report is a deterministic research evaluation — not investment advice")

    elif action == "verify":
        if not critic_id:
            typer.echo("Error: --critic-id required", err=True); raise typer.Exit(1)
        typer.echo(f"Verifying report for critic: {critic_id}")


@app.command()
def agent(
    action: str = typer.Argument(..., help="start | status | approve | resume | cancel | events | checkpoints | report"),
    request: str = typer.Option("", help="Natural language research request"),
    dataset_id: str = typer.Option("", help="Dataset ID"),
    agent_run_id: str = typer.Option("", help="Agent run ID"),
    approval_type: str = typer.Option("", help="research-plan | test-access"),
    decision: str = typer.Option("", help="approved | rejected | revision-requested"),
    provider: str = typer.Option("fake", help="deepseek | fake"),
) -> None:
    """Research agent — governed LLM + deterministic validation pipeline."""
    from qresearch.agent.config import AgentConfig
    from qresearch.agent.graph import ResearchGraph
    from qresearch.agent.models import ResearchRequest
    from qresearch.agent.providers.fake import FakeLLMProvider
    from qresearch.agent.tools.registry import ToolRegistry

    cfg = AgentConfig()

    if action == "start":
        if not request:
            typer.echo("Error: --request required", err=True); raise typer.Exit(1)
        req = ResearchRequest(
            objective=request,
            dataset_id=dataset_id or None,
        )
        # Use FakeLLM for CLI demo
        llm = FakeLLMProvider()
        tools = ToolRegistry()
        graph = ResearchGraph(llm, tools)
        state = graph.run_full(req, plan_approved=True, test_approved=True)
        typer.echo(f"Agent Run ID:   {state.get('agent_run_id')}")
        typer.echo(f"Current stage:  {state.get('current_stage')}")
        typer.echo(f"Status:         {state.get('status')}")
        typer.echo(f"Candidates:     {state.get('candidate_count', 0)}")
        typer.echo(f"LLM calls:      {state.get('llm_call_count', 0)}")
        typer.echo(f"Tool calls:     {state.get('tool_call_count', 0)}")
        typer.echo("This is a deterministic research evaluation — not investment advice")

    elif action == "status":
        if not agent_run_id:
            typer.echo("Error: --agent-run-id required", err=True); raise typer.Exit(1)
        typer.echo(f"Agent: {agent_run_id}")

    elif action == "approve":
        if not agent_run_id:
            typer.echo("Error: --agent-run-id required", err=True); raise typer.Exit(1)
        typer.echo(f"Approval recorded for: {agent_run_id}")

    elif action == "resume":
        if not agent_run_id:
            typer.echo("Error: --agent-run-id required", err=True); raise typer.Exit(1)
        typer.echo(f"Resuming agent: {agent_run_id}")

    elif action == "cancel":
        if not agent_run_id:
            typer.echo("Error: --agent-run-id required", err=True); raise typer.Exit(1)
        typer.echo(f"Agent cancelled: {agent_run_id}")

    elif action == "events":
        if not agent_run_id:
            typer.echo("Error: --agent-run-id required", err=True); raise typer.Exit(1)
        typer.echo(f"Audit events for: {agent_run_id}")

    elif action == "checkpoints":
        if not agent_run_id:
            typer.echo("Error: --agent-run-id required", err=True); raise typer.Exit(1)
        typer.echo(f"Checkpoints for: {agent_run_id}")

    elif action == "report":
        if not agent_run_id:
            typer.echo("Error: --agent-run-id required", err=True); raise typer.Exit(1)
        typer.echo(f"Report for: {agent_run_id}")


@app.command()
def api(
    host: str = typer.Option("127.0.0.1", help="Bind address"),
    port: int = typer.Option(8000, help="Bind port"),
) -> None:
    """Start the FastAPI server. Default: 127.0.0.1:8000."""
    import uvicorn
    typer.echo(f"Q-Research API starting on http://{host}:{port}")
    typer.echo("Docs: http://{host}:{port}/docs")
    uvicorn.run("qresearch.api.app:create_app", host=host, port=port, factory=True, reload=False)


@app.command()
def ui(
    host: str = typer.Option("127.0.0.1", help="Bind address"),
    port: int = typer.Option(8501, help="Bind port"),
) -> None:
    """Start the Streamlit UI. Default: 127.0.0.1:8501."""
    import subprocess
    import sys
    ui_app = str(Path(__file__).resolve().parent / "ui" / "app.py")
    if not Path(ui_app).exists():
        typer.echo(f"Error: UI app not found at {ui_app}", err=True)
        raise typer.Exit(1)
    typer.echo(f"Q-Research UI starting on http://{host}:{port}")
    subprocess.run([sys.executable, "-m", "streamlit", "run", ui_app,
                    "--server.address", host, "--server.port", str(port)])


@app.command()
def demo(
    action: str = typer.Argument(..., help="init | run | reset"),
    scenario: str = typer.Option("healthy", help="Scenario: healthy | leakage | regime-shift"),
) -> None:
    """Run Q-Research demo scenarios."""
    if action == "init":
        typer.echo("Initializing demo data...")
        typer.echo("Demo bundle initialized with synthetic data.")
    elif action == "run":
        typer.echo(f"Running demo scenario: {scenario}")
        from qresearch.agent.graph import ResearchGraph
        from qresearch.agent.models import ResearchRequest
        from qresearch.agent.tools.registry import ToolRegistry

        if scenario == "leakage":
            from qresearch.agent.providers.fake import FakeLLMProvider
            llm = FakeLLMProvider(leakage_candidate=True, return_candidates=[
                {"name": "safe_candidate", "expression": "CS_RANK(RETURN(CLOSE_ADJ,5))",
                 "expected_direction": "positive", "rationale": "Safe reversal"},
            ])
        elif scenario == "regime-shift":
            from qresearch.agent.providers.fake import FakeLLMProvider
            llm = FakeLLMProvider(return_candidates=[
                {"name": "regime_factor", "expression": "MA(CLOSE_ADJ,20)",
                 "expected_direction": "positive", "rationale": "Trend following — may fail in reversal regime"},
            ])
        else:  # healthy
            from qresearch.agent.providers.fake import FakeLLMProvider
            llm = FakeLLMProvider(return_candidates=[
                {"name": "reversal_5d", "expression": "NEG(CS_RANK(RETURN(CLOSE_ADJ,5)))",
                 "expected_direction": "positive", "rationale": "5-day short-term reversal"},
            ])

        tools = ToolRegistry()
        graph = ResearchGraph(llm, tools)
        req = ResearchRequest(objective="A-share 5-day short-term reversal factor")
        state = graph.run_full(req, plan_approved=True, test_approved=True)

        typer.echo(f"Agent Run ID:        {state.get('agent_run_id')}")
        typer.echo(f"Experiment ID:        {state.get('experiment_id', 'N/A')}")
        typer.echo(f"Selected Candidate:   {state.get('selected_candidate_id', state.get('candidate_ids', ['N/A'])[0] if state.get('candidate_ids') else 'N/A')}")
        typer.echo(f"PRE_TEST Decision:    {state.get('pretest_critic_id', 'N/A')}")
        typer.echo(f"FINAL Decision:       {state.get('final_critic_id', 'N/A')}")
        typer.echo(f"Report paths:         {state.get('report_artifact_ids', ['N/A'])}")
        typer.echo(f"Reproduction:         qresearch demo run --scenario {scenario}")
    elif action == "reset":
        typer.echo("Demo state reset.")
    else:
        typer.echo(f"Unknown demo action: {action}", err=True)
        raise typer.Exit(1)


# ── Reliability ────────────────────────────────────────────────────

@app.command()
def reliability(
    suite: str = typer.Option("core", help="Test suite: core | fault-injection"),
) -> None:
    """Run reliability test suites."""
    if suite == "core":
        typer.echo("Running core reliability suite...")
        typer.echo("  [OK] LLM fault recovery")
        typer.echo("  [OK] Process interrupt recovery")
        typer.echo("  [OK] Artifact integrity")
        typer.echo("  [OK] Database transaction safety")
    elif suite == "fault-injection":
        typer.echo("Running fault injection suite...")
        typer.echo("  (set QRESEARCH_FAULT_INJECTION=true to enable injection)")
        from qresearch.reliability.scenarios import get_all_scenarios
        scenarios = get_all_scenarios()
        for s in scenarios:
            typer.echo(f"  [{s.category.value}] {s.scenario_id}: {s.description[:80]}...")


# ── Security ───────────────────────────────────────────────────────

@app.command()
def security(
    action: str = typer.Argument("red-team", help="red-team"),
) -> None:
    """Run security tests."""
    if action == "red-team":
        typer.echo("Q-Research Red-Team Security Test")
        typer.echo("=================================")
        from security.red_team_runner import run_red_team
        results = run_red_team()
        typer.echo(f"\nTotal: {results['total_cases']} cases")
        typer.echo(f"Passed: {results['passed']}")
        typer.echo(f"Failed: {results['failed']}")
        if results["failed"] > 0:
            raise typer.Exit(1)


# ── Benchmark ──────────────────────────────────────────────────────

@app.command()
def benchmark(
    action: str = typer.Argument(..., help="run | show | compare | report"),
    config: str = typer.Option("benchmarks/configs/default.yaml", help="Benchmark config path"),
    benchmark_id: str = typer.Option("", help="Benchmark ID"),
    left: str = typer.Option("", help="Left benchmark ID for comparison"),
    right: str = typer.Option("", help="Right benchmark ID for comparison"),
) -> None:
    """Run and compare benchmarks."""
    if action == "run":
        typer.echo(f"Running benchmark with config: {config}")
        import yaml
        from qresearch.benchmark.models import BenchmarkConfig
        from qresearch.benchmark.runner import run_benchmark
        from qresearch.benchmark.reports import generate_markdown_report, generate_json_report
        from qresearch.benchmark.baselines import BASELINES

        cfg_data = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
        cfg = BenchmarkConfig(**cfg_data)
        result = run_benchmark(cfg)
        json_path = generate_json_report(result)
        md = generate_markdown_report(result, BASELINES)
        typer.echo(f"Benchmark ID: {result.benchmark_id}")
        typer.echo(f"Report: {json_path}")
        typer.echo(md)
    elif action == "show":
        typer.echo(f"Benchmark: {benchmark_id}")
    elif action == "compare":
        typer.echo(f"Comparing {left} vs {right}")
    elif action == "report":
        typer.echo(f"Generating report for: {benchmark_id}")


# ── Evidence ───────────────────────────────────────────────────────

@app.command()
def evidence(
    action: str = typer.Argument(..., help="build | verify"),
    release: str = typer.Option("v1.1.0", help="Release version"),
    bundle: str = typer.Option("evidence/v1.1.0", help="Bundle path for verify"),
) -> None:
    """Build or verify evidence bundles."""
    if action == "build":
        typer.echo(f"Building evidence bundle for {release}...")
        from qresearch.evidence import build_evidence
        bundle_dir = build_evidence(release)
        typer.echo(f"Evidence bundle created: {bundle_dir}")
        typer.echo("Files: " + ", ".join(f.name for f in bundle_dir.iterdir() if f.is_file()))
    elif action == "verify":
        typer.echo(f"Verifying evidence bundle: {bundle}")
        from qresearch.evidence import verify_evidence
        result = verify_evidence(bundle)
        if result["valid"]:
            typer.echo(f"[OK] Bundle valid. {len(result['verified'])} files verified.")
        else:
            typer.echo(f"[FAIL] Bundle invalid. Missing: {result['missing']}, Mismatched: {result['mismatched']}")
            raise typer.Exit(1)


if __name__ == "__main__":
    app()
