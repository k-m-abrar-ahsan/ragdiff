"""The result every check returns (PRD §8, D3)."""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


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


def skipped(name: str, reason: str) -> CheckResult:
    """Return a SKIP result with the reason as its detail."""
    return CheckResult(name=name, status=CheckStatus.SKIP, score=None, detail=reason)
