from importlib.metadata import version

from typer.testing import CliRunner

from ragdiff.cli import app

runner = CliRunner()


def test_help_exits_zero() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "Usage" in result.output


def test_version_matches_package_metadata() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.output.strip() == f"ragdiff {version('ragdiff')}"


def test_unknown_option_exits_two() -> None:
    result = runner.invoke(app, ["--no-such-option"])
    assert result.exit_code == 2
