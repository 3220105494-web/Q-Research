"""Test package imports and metadata."""
import qresearch


def test_import_succeeds():
    assert qresearch.__version__ == "1.1.0"


def test_cli_import():
    from qresearch import cli
    assert cli.app is not None
