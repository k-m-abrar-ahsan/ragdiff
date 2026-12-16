"""Command-line interface for ragdiff."""

import os
import sys
from collections.abc import Iterable
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, NoReturn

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
from ragdiff.report.console import make_console, print_run, print_runs
from ragdiff.report.json import run_to_json, runs_to_json, write_json
from ragdiff.report.summary import redaction_warnings
from ragdiff.runner import STORE_FOLDER, CaseOutcome, Runner
from ragdiff.scaffold import create_starter_files
from ragdiff.store.runs import RunStore, StoreError
from ragdiff.validation import coverage_warnings, ping, summarize

_MAX_WARNINGS = 20


class OutputFormat(StrEnum):
    """How to print a run."""

    CONSOLE = "console"
    JSON = "json"


@dataclass(frozen=True)
class _Options:
    """Options that every command has."""

    config: Path
    verbose: bool


FormatOption = Annotated[OutputFormat, typer.Option("--format", help="How to print the results.")]
AllOption = Annotated[
    bool, typer.Option("--all", help="List every failure and error, not just the first 20.")
]
OutputOption = Annotated[
    Path | None,
    typer.Option(
        "--output",
        "-o",
        metavar="FILE",
        help="Write the JSON to this file instead, always as UTF-8. Needs --format json.",
    ),
]
VerboseOption = Annotated[
    bool, typer.Option("--verbose", help="Also print tracebacks of a Python target's errors.")
]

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
    verbose: VerboseOption = False,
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

    Example: ragdiff init, then ragdiff validate, then ragdiff run --tag base
    """
    context.obj = _Options(config, verbose)


@app.command()
def init(context: typer.Context, verbose: VerboseOption = False) -> None:
    """Create a starter config and dataset here. Existing files are left alone.

    Example: ragdiff init
    """
    path = _options(context).config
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
    verbose: VerboseOption = False,
) -> None:
    """Check the config and dataset, and summarize the dataset.

    Example: ragdiff validate --ping
    """
    path = _options(context).config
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
        _ping(console, _options(context, verbose), config, dataset)


@app.command()
def run(
    context: typer.Context,
    tag: Annotated[
        str, typer.Option("--tag", help="A name for this run: letters, digits, '.', '_' and '-'.")
    ],
    only_tags: Annotated[
        str | None,
        typer.Option("--only-tags", help="Run only cases with one of these tags: t1,t2"),
    ] = None,
    overwrite: Annotated[
        bool, typer.Option("--overwrite", help="Replace an earlier run with the same tag.")
    ] = False,
    no_judge: Annotated[
        bool, typer.Option("--no-judge", help="Skip the LLM judge, which isn't available yet.")
    ] = False,
    output_format: FormatOption = OutputFormat.CONSOLE,
    output: OutputOption = None,
    show_all: AllOption = False,
    verbose: VerboseOption = False,
) -> None:
    """Ask the target every question, check the answers and save the run.

    Failing checks still exit with 0. Exits with 2 if every case had an error.

    Example: ragdiff run --tag base --no-judge
    """
    options = _options(context, verbose)
    _check_output(output, output_format)
    filters = None if only_tags is None else [t.strip() for t in only_tags.split(",") if t.strip()]
    if filters == []:
        raise typer.BadParameter("give at least one tag", param_hint="--only-tags")

    messages = make_console(sys.stderr)
    config = _load_config(options.config)
    if config.judge.enabled and not no_judge:
        _warn(messages, ["the judge isn't available yet, continuing without it"])
    try:
        runner = Runner(
            config,
            options.config,
            os.environ,
            tag=tag,
            only_tags=filters or (),
            overwrite=overwrite,
        )
    except (ConfigError, DatasetError, LanguageFileError, StoreError) as error:
        _fail([str(error)], error.traceback if isinstance(error, ConfigError) else None, options)
    _warn(messages, runner.dataset.warnings)

    def print_tracebacks(outcome: CaseOutcome) -> None:
        for traceback in outcome.tracebacks if options.verbose else ():
            _say(messages, f"\nCase '{outcome.case.id}':\n{traceback}")

    try:
        report = run_async(runner.run(print_tracebacks))
    except StoreError as error:
        _print_errors([str(error)])
        leave(2, runner.running_calls())
    except KeyboardInterrupt:
        saved = f" Finished cases are in {runner.folder}" if runner.folder else ""
        _print_errors([f"stopped.{saved}"])
        leave(2, runner.running_calls(), warn=False)

    if output_format is OutputFormat.JSON:
        written = _write_json(run_to_json(report.run), output)
        _warn(messages, [*report.warnings, *redaction_warnings(report.run.meta)])
    else:
        written = True
        print_run(make_console(), report.run, report.warnings, show_all=show_all)
    footer = messages if output_format is OutputFormat.JSON else make_console()
    _say(footer, f"\nSaved in {runner.folder}\nView again: ragdiff show {tag}")
    if report.all_failed:
        _print_errors(["every case had an error"])
    leave(2 if report.all_failed or not written else 0, runner.running_calls())


@app.command()
def show(
    context: typer.Context,
    tag: Annotated[str | None, typer.Argument(help="Which run. Omit to list all runs.")] = None,
    output_format: FormatOption = OutputFormat.CONSOLE,
    output: OutputOption = None,
    show_all: AllOption = False,
    verbose: VerboseOption = False,
) -> None:
    """Print a saved run, or list all runs, newest first.

    Example: ragdiff show base
    """
    _check_output(output, output_format)
    # The config isn't read, so old runs can be shown even if it is broken or gone.
    store = RunStore(_options(context).config.parent / STORE_FOLDER)
    console = make_console()
    saved = None
    runs = []
    try:
        if tag is not None:
            saved = store.load(tag)
        else:
            runs = [(meta, store.count_cases(meta)) for meta in reversed(store.list_runs())]
    except StoreError as error:
        _fail([str(error)])
    if output_format is OutputFormat.JSON:
        if not _write_json(run_to_json(saved) if saved else runs_to_json(runs), output):
            raise typer.Exit(2)
    elif saved:
        print_run(console, saved, show_all=show_all)
    elif runs:
        print_runs(console, runs)
    else:
        _say(console, "No runs yet. Start one with: ragdiff run --tag NAME")


def _ping(console: Console, options: _Options, config: Config, dataset: Dataset) -> NoReturn:
    redactor = Redactor(config, os.environ)
    try:
        adapter = create_adapter(config, options.config.parent, os.environ, redactor)
    except ConfigError as error:
        _fail([str(error)], error.traceback, options)
    report = run_async(ping(adapter, config, dataset.cases[0], redactor))
    console.print()
    for line in report.lines(config):
        _say(console, line)
    if options.verbose and report.traceback:
        _say(make_console(sys.stderr), f"\n{report.traceback}")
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


def _check_output(output: Path | None, output_format: OutputFormat) -> None:
    """Stop before a long run if its JSON couldn't be written."""
    if output is None:
        return
    if output_format is not OutputFormat.JSON:
        raise typer.BadParameter("only works with --format json", param_hint="--output")
    if output.is_dir():
        raise typer.BadParameter(f"{output} is a folder", param_hint="--output")
    if not output.parent.is_dir():
        raise typer.BadParameter(f"no folder {output.parent}", param_hint="--output")


def _write_json(data: dict[str, Any], output: Path | None) -> bool:
    """Write to the file or standard output. Returns False if the file can't be written."""
    try:
        write_json(data, output)
    except OSError as error:
        if output is None:
            raise
        _print_errors([f"cannot write {output}: {error.strerror}"])
        return False
    if output is not None:
        _say(make_console(sys.stderr), f"Wrote {output}")
    return True


def _say(console: Console, line: str) -> None:
    console.print(Text(line), soft_wrap=True)


def _warn(console: Console, warnings: Iterable[str]) -> None:
    lines = list(warnings)
    for line in lines[:_MAX_WARNINGS]:
        console.print(Text(f"Warning: {line}", style="yellow"), soft_wrap=True)
    if len(lines) > _MAX_WARNINGS:
        _say(console, f"... and {len(lines) - _MAX_WARNINGS} more warnings")


def _fail(
    problems: Iterable[str], traceback: str | None = None, options: _Options | None = None
) -> NoReturn:
    """Print errors and exit with code 2. The traceback is shown only with --verbose."""
    if traceback and options and options.verbose:
        _say(make_console(sys.stderr), f"{traceback}\n")
    _print_errors(problems)
    raise typer.Exit(2)


def _print_errors(problems: Iterable[str]) -> None:
    console = make_console(sys.stderr)
    for problem in problems:
        console.print(Text(f"Error: {problem}", style="bold red"), soft_wrap=True)


def _options(context: typer.Context, verbose: bool = False) -> _Options:
    """Return the options given before the command, with --verbose also allowed after it."""
    options: _Options = context.obj
    return replace(options, verbose=options.verbose or verbose)
