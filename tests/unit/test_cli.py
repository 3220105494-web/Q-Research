"""Test CLI commands."""
from typer.testing import CliRunner

from qresearch.cli import app

runner = CliRunner()


def test_help():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "qresearch" in result.stdout


def test_init():
    result = runner.invoke(app, ["init", "--name", "test-project"])
    assert result.exit_code == 0
    assert "test-project" in result.stdout


def test_data_validate():
    result = runner.invoke(app, ["data", "validate", "--dataset-id", "test-ds"])
    assert result.exit_code == 1  # No such dataset, but CLI runs
