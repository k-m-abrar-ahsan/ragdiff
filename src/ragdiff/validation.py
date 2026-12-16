"""Summarize a dataset and try out the target, for `ragdiff validate` (PRD §7, D98, D99)."""

import time
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from ragdiff.adapters.base import Adapter, FieldReport, TargetError, shorten
from ragdiff.adapters.mapping import inspect_response
from ragdiff.config import Config, HttpTarget, ResponseMap
from ragdiff.dataset.schema import GoldenCase
from ragdiff.redact import Redactor

_LOST_CHECKS = {
    "contexts": "the retrieval and citation checks will be skipped",
    "citations": "the citation check will be skipped",
}


def summarize(cases: Sequence[GoldenCase]) -> list[str]:
    """Return the dataset's counts, one line each."""
    return [
        f"by type: {_counts(case.type for case in cases)}",
        f"by lang: {_counts(case.lang for case in cases)}",
        f"with expected_chunk_ids: {_with_chunks(cases)}",
        f"must_refuse: {_must_refuse(cases)}",
    ]


def coverage_warnings(cases: Sequence[GoldenCase]) -> list[str]:
    """Warn if the dataset can't show whole kinds of problems."""
    warnings = []
    if not _must_refuse(cases):
        warnings.append(
            "no case has must_refuse, so a target that makes up answers won't be noticed"
        )
    if not _with_chunks(cases):
        warnings.append("no case has expected_chunk_ids, so retrieval won't be checked")
    return warnings


@dataclass(frozen=True)
class PingReport:
    """What came back for one question. `error` is set when nothing usable did."""

    case_id: str
    latency_ms: float
    error: str | None = None
    fields: list[FieldReport] = field(default_factory=list)
    keys: list[str] | None = None
    traceback: str | None = None  # redacted, for --verbose only

    @property
    def ok(self) -> bool:
        """Whether a run could use this target."""
        return self.error is None and not any(report.problem for report in self.fields)

    def lines(self, config: Config) -> list[str]:
        """Describe the result, naming the setting to fix for each problem."""
        took = f"{self.latency_ms:.0f} ms"
        if self.error is not None:
            return [f"Ping failed for case '{self.case_id}' after {took}: {self.error}"]
        lines = [f"Ping: the target replied to case '{self.case_id}' in {took}"]
        http = isinstance(config.target, HttpTarget)
        for report in self.fields:
            if report.problem:
                fix = f"; fix {report.setting}" if http else ""
                lines.append(f"  {report.name}: PROBLEM, {report.problem}{fix}")
            elif report.found is None:
                fix = f" (if the target returns them, set {report.setting})" if http else ""
                lines.append(f"  {report.name}: not returned, so {_LOST_CHECKS[report.name]}{fix}")
            else:
                lines.append(f"  {report.name}: OK, {report.found}")
        incomplete = any(report.problem or report.found is None for report in self.fields)
        if incomplete and self.keys is not None:
            names = ", ".join(self.keys) or "none"
            lines.append(f"  Top-level keys in the response: {shorten(names)}")
        return lines


async def ping(
    adapter: Adapter, config: Config, case: GoldenCase, redactor: Redactor
) -> PingReport:
    """Send one question and compare the response with the contract."""
    target = config.target
    paths = target.response_map if isinstance(target, HttpTarget) else ResponseMap()
    started = time.perf_counter()
    try:
        data = await adapter.fetch(case.question, case.lang)
    except TargetError as error:
        return PingReport(case.id, _elapsed(started), error=str(error), traceback=error.traceback)
    finally:
        await adapter.aclose()
    latency_ms = _elapsed(started)
    # Strict redaction, short secrets included: this is only printed, never scored.
    fields = inspect_response(data, paths, redactor.error)
    keys = [redactor.error(key) for key in data] if isinstance(data, dict) else None
    return PingReport(case.id, latency_ms, fields=fields, keys=keys)


def _elapsed(started: float) -> float:
    return (time.perf_counter() - started) * 1000


def _counts(values: Iterable[str]) -> str:
    return ", ".join(f"{value} {count}" for value, count in Counter(values).most_common())


def _with_chunks(cases: Sequence[GoldenCase]) -> int:
    return sum(bool(case.expected_chunk_ids) for case in cases)


def _must_refuse(cases: Sequence[GoldenCase]) -> int:
    return sum(case.must_refuse for case in cases)
