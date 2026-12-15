"""Command-line interface for ragdiff."""

from typing import Annotated

import typer

from ragdiff import __version__

app = typer.Typer(
    name="ragdiff",
    no_args_is_help=True,
    # Local variables in a crash report could include secrets (D27).
    pretty_exceptions_show_locals=False,
)


def _print_version(value: bool) -> None:
    if value:
        typer.echo(f"ragdiff {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_print_version,
            is_eager=True,
            help="Show the ragdiff version and exit.",
        ),
    ] = False,
) -> None:
    """Tell whether a RAG change is a real improvement, a real regression, or noise.

    Example: ragdiff --version
    """
