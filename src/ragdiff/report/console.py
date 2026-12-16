"""Print a run in the terminal (PRD §12, D90-D95)."""

import io
import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TextIO

from rich.console import Console
from rich.table import Table
from rich.text import Text

from ragdiff.adapters.base import shorten
from ragdiff.checks.base import (
    AMBIGUOUS,
    CRASHED,
    EMPTY,
    FLAGS,
    CheckResult,
    CheckStatus,
    is_crashed,
)
from ragdiff.store.runs import Run

MAX_LISTED = 20

_ENCODING_HINT = (
    "Some characters can't be shown here and were replaced with '?'. "
    "Use Windows Terminal or --format json."
)


@dataclass(frozen=True)
class _Line:
    """A case to list under the heading `group`."""

    group: str
    case_id: str
    detail: str


def make_console(stream: TextIO | None = None) -> Console:
    """Return a console that replaces characters it can't print instead of crashing.

    Redirected output on Windows often uses an old code page without Bangla.
    """
    stream = stream or sys.stdout
    if isinstance(stream, io.TextIOWrapper):
        stream.reconfigure(errors="replace")
    return Console(file=stream, highlight=False)


def print_run(
    console: Console, run: Run, warnings: Iterable[str] = (), *, show_all: bool = False
) -> None:
    """Print the summary, the problem cases and the warnings.

    Lists at most 20 failures and 20 errors, unless `show_all`. Works from stored data only,
    so a saved run looks the same as one that just finished.
    """
    parts = _build(run, list(warnings), show_all)
    if not _can_show(parts, console.encoding):
        console.print(Text(_ENCODING_HINT, style="yellow"), soft_wrap=True)
        console.print()
    for part in parts:
        console.print(part, soft_wrap=isinstance(part, Text))


def percentile(values: Sequence[float], percent: float) -> float:
    """Return a percentile, interpolating between the two nearest values."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * percent / 100
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _can_show(parts: list[Text | Table], encoding: str) -> bool:
    plain = Console(file=io.StringIO(), width=200)
    for part in parts:
        plain.print(part)
    assert isinstance(plain.file, io.StringIO)
    try:
        plain.file.getvalue().encode(encoding)
    except UnicodeEncodeError:
        return False
    return True


def _build(run: Run, warnings: list[str], show_all: bool) -> list[Text | Table]:
    parts: list[Text | Table] = [*_header(run), Text(), _summary(run.results_by_check()), Text()]
    parts += _totals(run)

    failures = [
        _Line(name, case_id, check.detail)
        for name, checks in run.results_by_check().items()
        for case_id, check in checks
        if check.status is CheckStatus.FAIL
    ]
    cases = len({line.case_id for line in failures})
    title = f"Failing cases: {cases} ({_count(len(failures), 'failed check')})"
    parts += _listing(title, failures, show_all)

    errors = [
        _Line("target error", response.case_id, response.error)
        for response in run.responses
        if response.error is not None
    ]
    errors += [
        _Line(name, case_id, check.detail)
        for name, checks in run.results_by_check().items()
        for case_id, check in checks
        if is_crashed(check)
    ]
    parts += _listing(f"Errors: {len(errors)}", errors, show_all)

    warnings = [*warnings, *_redactions(run)]
    if warnings:
        parts += [Text(), Text("Warnings", style="bold yellow")]
        parts += [Text(f"  {warning}") for warning in warnings]
    return parts


def _header(run: Run) -> list[Text]:
    meta = run.meta
    line = Text("Run ")
    line.append(meta.tag, style="bold")
    line.append(f": {_count(len(run.responses), 'case')}")
    if meta.duration_s is not None:
        line.append(f" in {_duration(meta.duration_s)}")
    line.append(f", dataset {meta.dataset_hash[:8]}")
    if not meta.filters:
        return [line]
    banner = f"PARTIAL RUN (--only-tags {','.join(meta.filters)})"
    return [line, Text(shorten(banner), style="bold black on yellow")]


def _summary(results: dict[str, list[tuple[str, CheckResult]]]) -> Table:
    table = Table(box=None, pad_edge=False, padding=(0, 3, 0, 0))
    table.add_column("Check", overflow="fold")
    for name in ("Passed", "Failed", "Skipped", "Average score"):
        table.add_column(name, justify="right", no_wrap=True)
    for name, found in results.items():
        checks = [check for _, check in found]
        counts = Counter(check.status for check in checks)
        failed = counts[CheckStatus.FAIL]
        table.add_row(
            Text(name, style="bold"),
            str(counts[CheckStatus.PASS]),
            Text(str(failed), style="bold red" if failed else ""),
            str(counts[CheckStatus.SKIP]),
            _average([check.score for check in checks if check.score is not None]),
        )
        metrics = dict.fromkeys(key for check in checks for key in check.metrics)
        for metric in metrics:
            if metric not in FLAGS:
                values = [c.metrics[metric] for c in checks if metric in c.metrics]
                table.add_row(Text(f"  {metric}"), "", "", "", _average(values))
    return table


def _totals(run: Run) -> list[Text]:
    """Return the counts that must never be hidden, even when they are 0."""
    flags = Counter(flag for result in run.results for c in result.checks for flag in c.metrics)
    counts = {
        "Target errors": sum(response.error is not None for response in run.responses),
        "Ambiguous partial refusals": flags[AMBIGUOUS],
        "Empty answers": flags[EMPTY],
        "Crashed checks": flags[CRASHED],
    }
    lines = [
        Text(f"{name}: {count}", style="bold yellow" if count else "")
        for name, count in counts.items()
    ]
    # A refused connection or a timeout says nothing about how fast the target answers.
    latencies = [
        response.latency_ms
        for response in run.responses
        if response.error is None and response.latency_ms is not None
    ]
    if latencies:
        p50, p95 = (_milliseconds(percentile(latencies, percent)) for percent in (50, 95))
        lines.append(Text(f"Latency: p50 {p50}, p95 {p95} ({_count(len(latencies), 'answer')})"))
    return lines


def _listing(title: str, lines: list[_Line], show_all: bool) -> list[Text]:
    if not lines:
        return []
    shown = lines if show_all else lines[:MAX_LISTED]
    parts = [Text(), Text(title, style="bold red")]
    group = None
    for line in shown:
        if line.group != group:
            group = line.group
            parts.append(Text(f"  {group}", style="bold"))
        text = Text("    ")
        text.append(shorten(line.case_id), style="cyan")
        text.append(f"  {shorten(line.detail)}")
        parts.append(text)
    hidden = len(lines) - len(shown)
    if hidden:
        parts.append(Text(f"  ... and {hidden} more (use --all)", style="dim"))
    return parts


def _redactions(run: Run) -> list[str]:
    """Say whose values were redacted, since that can change scores (D84)."""
    lines = [
        f"{name}'s value was redacted {'once' if count == 1 else f'{count} times'} "
        "in the target's responses"
        for name, count in run.meta.redactions.items()
    ]
    if lines:
        lines.append("If a redacted value isn't a secret, add its name to redaction.ignore_env")
    return lines


def _average(values: list[float]) -> str:
    return f"{sum(values) / len(values):.2f}" if values else "-"


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}{'' if number == 1 else 's'}"


def _milliseconds(value: float) -> str:
    return f"{value:.0f} ms" if value < 999.5 else f"{value / 1000:.1f} s"


def _duration(seconds: float) -> str:
    if seconds < 59.95:
        return f"{seconds:.1f} s"
    minutes, rest = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes} min" if hours else f"{minutes} min {rest} s"
