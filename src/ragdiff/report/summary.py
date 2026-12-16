"""The numbers behind every report of one run (PRD D90, D91)."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from ragdiff.checks.base import AMBIGUOUS, CRASHED, EMPTY, FLAGS, CheckResult, CheckStatus
from ragdiff.store.runs import Run, RunMeta


@dataclass(frozen=True)
class CheckSummary:
    """One check over all cases. Averages are None if there is nothing to average."""

    passed: int
    failed: int
    skipped: int
    average_score: float | None
    metrics: dict[str, float]


@dataclass(frozen=True)
class Summary:
    """A run in numbers. The counts are shown even when they are 0, so nothing is hidden."""

    cases: int
    target_errors: int
    ambiguous_partials: int
    empty_answers: int
    crashed_checks: int
    answered: int
    latency_p50_ms: float | None
    latency_p95_ms: float | None
    checks: dict[str, CheckSummary]


def summarize_run(run: Run) -> Summary:
    """Count results and average scores."""
    flags = Counter(flag for result in run.results for c in result.checks for flag in c.metrics)
    # A refused connection or a timeout says nothing about how fast the target answers.
    latencies = [
        response.latency_ms
        for response in run.responses
        if response.error is None and response.latency_ms is not None
    ]
    errors = sum(response.error is not None for response in run.responses)
    return Summary(
        cases=len(run.responses),
        target_errors=errors,
        ambiguous_partials=flags[AMBIGUOUS],
        empty_answers=flags[EMPTY],
        crashed_checks=flags[CRASHED],
        answered=len(run.responses) - errors,
        latency_p50_ms=percentile(latencies, 50) if latencies else None,
        latency_p95_ms=percentile(latencies, 95) if latencies else None,
        checks={
            name: _summarize_check([check for _, check in found])
            for name, found in run.results_by_check().items()
        },
    )


def percentile(values: Sequence[float], percent: float) -> float:
    """Return a percentile, interpolating between the two nearest values."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * percent / 100
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def redaction_warnings(meta: RunMeta) -> list[str]:
    """Say whose values were redacted, since that can change scores (D84)."""
    lines = [
        f"{name}'s value was redacted {'once' if count == 1 else f'{count} times'} "
        "in the target's responses"
        for name, count in meta.redactions.items()
    ]
    if lines:
        lines.append("If a redacted value isn't a secret, add its name to redaction.ignore_env")
    return lines


def _summarize_check(checks: list[CheckResult]) -> CheckSummary:
    counts = Counter(check.status for check in checks)
    names = dict.fromkeys(key for check in checks for key in check.metrics if key not in FLAGS)
    scores = [check.score for check in checks if check.score is not None]
    return CheckSummary(
        passed=counts[CheckStatus.PASS],
        failed=counts[CheckStatus.FAIL],
        skipped=counts[CheckStatus.SKIP],
        average_score=sum(scores) / len(scores) if scores else None,
        metrics={
            name: _mean([check.metrics[name] for check in checks if name in check.metrics])
            for name in names
        },
    )


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)
