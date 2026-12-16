"""The result every check returns (PRD §8, D3)."""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

# Metrics that mark a result for separate counting, rather than measure something.
AMBIGUOUS, EMPTY, CRASHED = "ambiguous", "empty", "crashed"
FLAGS = frozenset({AMBIGUOUS, EMPTY, CRASHED})


class CheckStatus(StrEnum):
    """Outcome of a check. SKIP means there was nothing to check."""

    PASS = "pass"
    FAIL = "fail"
    SKIP = "skip"


class CheckResult(BaseModel):
    """One check on one case. `metrics` holds extra numbers that don't affect the status."""

    model_config = ConfigDict(frozen=True)

    name: str
    status: CheckStatus
    score: float | None
    detail: str
    metrics: dict[str, float] = Field(default_factory=dict)


def crashed(name: str, reason: str) -> CheckResult:
    """Return the result of a check that could not run because of a bug or bad input."""
    return CheckResult(
        name=name,
        status=CheckStatus.SKIP,
        score=None,
        detail=f"check crashed: {reason}",
        metrics={CRASHED: 1.0},
    )


def is_crashed(result: CheckResult) -> bool:
    """Whether the check crashed, which reports must count separately (D88)."""
    return CRASHED in result.metrics


def skipped(name: str, reason: str) -> CheckResult:
    """Return a SKIP result with the reason as its detail."""
    return CheckResult(name=name, status=CheckStatus.SKIP, score=None, detail=reason)
