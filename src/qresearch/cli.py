"""Q-Research CLI — Phase 0.5 skeleton."""
import typer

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
    action: str = typer.Argument(..., help="ingest | validate"),
    source: str = typer.Option("local-parquet", help="Data source"),
    path: str = typer.Option("", help="Path to data"),
) -> None:
    """Data management commands."""
    if action == "ingest":
        typer.echo(f"Ingesting data from {source}:{path}")
    elif action == "validate":
        typer.echo("Validating dataset")


@app.command()
def run(
    request: str = typer.Option(..., help="Path to research request YAML"),
    dataset: str = typer.Option("demo-v1", help="Dataset ID"),
) -> None:
    """Run a research experiment."""
    typer.echo(f"Running research: {request} on dataset {dataset}")


@app.command()
def report(build: str = typer.Option(..., help="Run ID to build report for")) -> None:
    """Build research report."""
    typer.echo(f"Building report for run {build}")


if __name__ == "__main__":
    app()
