"""Command-line interface for ragdiff."""

import os
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Annotated, NoReturn

import typer
from rich.console import Console
from rich.text import Text

from ragdiff import __version__
from ragdiff.adapters.create import create_adapter
from ragdiff.aio import leave, run_async
from ragdiff.config import Config, ConfigError, load_config, typed_secret_warnings
from ragdiff.dataset.loader import Dataset, DatasetError, load_dataset
from ragdiff.lang.wordlists import LanguageFileError
from ragdiff.languages import Languages
from ragdiff.redact import Redactor
from ragdiff.report.console import make_console
from ragdiff.scaffold import create_starter_files
from ragdiff.validation import coverage_warnings, ping, summarize

_MAX_WARNINGS = 20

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
    context: typer.Context,
    config: Annotated[
        Path, typer.Option("--config", help="The config file. Other paths are relative to it.")
    ] = Path("ragdiff.yaml"),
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

    Example: ragdiff init, then ragdiff validate
    """
    context.obj = config


@app.command()
def init(context: typer.Context) -> None:
    """Create a starter config and dataset here. Existing files are left alone.

    Example: ragdiff init
    """
    path: Path = context.obj
    console = make_console()
    try:
        for line in create_starter_files(path):
            _say(console, line)
    except OSError as error:
        _fail([f"cannot create {error.filename}: {error.strerror}"])
    _say(console, f"\nNext: set `target` in {path}, then run: ragdiff validate --ping")


@app.command()
def validate(
    context: typer.Context,
    ping_target: Annotated[
        bool,
        typer.Option("--ping", help="Also send the first question to the target, once."),
    ] = False,
) -> None:
    """Check the config and dataset, and summarize the dataset.

    Example: ragdiff validate --ping
    """
    path: Path = context.obj
    console = make_console()
    config = _load_config(path)
    dataset = _load_dataset(config)

    _say(console, f"Config {path}: OK")
    count = len(dataset.cases)
    _say(console, f"Dataset {config.dataset}: {count} case{'' if count == 1 else 's'}")
    for line in summarize(dataset.cases):
        _say(console, f"  {line}")
    _warn(
        console,
        [*typed_secret_warnings(config), *coverage_warnings(dataset.cases), *dataset.warnings],
    )
    if ping_target:
        _ping(console, path, config, dataset)


def _ping(console: Console, path: Path, config: Config, dataset: Dataset) -> NoReturn:
    redactor = Redactor(config, os.environ)
    try:
        adapter = create_adapter(config, path.parent, os.environ, redactor)
    except ConfigError as error:
        _fail([str(error)])
    report = run_async(ping(adapter, config, dataset.cases[0], redactor))
    console.print()
    for line in report.lines(config):
        _say(console, line)
    leave(0 if report.ok else 2, adapter.running_calls())


def _load_config(path: Path) -> Config:
    if not path.exists():
        _fail([f"{path} not found (run ragdiff init to create one)"])
    try:
        return load_config(path)
    except ConfigError as error:
        _fail([str(error)])


def _load_dataset(config: Config) -> Dataset:
    """Load the dataset and the language files, reporting the problems of both."""
    problems = []
    dataset = None
    try:
        dataset = load_dataset(config.dataset, config.default_lang)
    except DatasetError as error:
        problems.append(str(error))
    try:
        languages = Languages(config)
        cases = dataset.cases if dataset else []
        for lang in {*config.languages, *(case.lang for case in cases)}:
            languages.classifier(lang)
    except LanguageFileError as error:
        problems.append(str(error))
    if dataset is None or problems:
        _fail(problems)
    return dataset


def _say(console: Console, line: str) -> None:
    console.print(Text(line), soft_wrap=True)


def _warn(console: Console, warnings: Iterable[str]) -> None:
    lines = list(warnings)
    for line in lines[:_MAX_WARNINGS]:
        console.print(Text(f"Warning: {line}", style="yellow"), soft_wrap=True)
    if len(lines) > _MAX_WARNINGS:
        _say(console, f"... and {len(lines) - _MAX_WARNINGS} more warnings")


def _fail(problems: Iterable[str]) -> NoReturn:
    """Print errors and exit with code 2."""
    console = make_console(sys.stderr)
    for problem in problems:
        console.print(Text(f"Error: {problem}", style="bold red"), soft_wrap=True)
    raise typer.Exit(2)
