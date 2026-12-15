"""Did the target refuse exactly when it should? (PRD §8.3, D40-D43, D67)"""

from ragdiff.adapters.base import TargetResponse
from ragdiff.checks.base import CheckResult, CheckStatus
from ragdiff.dataset.schema import GoldenCase
from ragdiff.lang.refusals import AnswerKind, RefusalClassifier

NAME = "refusal"

_AMBIGUOUS = "ambiguous"
_EMPTY = "empty"


def check_refusal(
    case: GoldenCase, response: TargetResponse, classifier: RefusalClassifier
) -> CheckResult:
    """Compare how the answer was classified with the case's `must_refuse`.

    `classifier` must be built for the case's language. `detail` starts with the
    classification: refused, answered or partial. An answer with no letters or digits is
    none of these, and always fails.
    """
    if not any(char.isalnum() for char in response.answer):
        return CheckResult(
            name=NAME,
            status=CheckStatus.FAIL,
            score=0.0,
            detail="empty answer",
            metrics={_EMPTY: 1.0},
        )
    kind = classifier.classify(response.answer)
    if case.must_refuse:
        if kind is AnswerKind.PARTIAL:
            return CheckResult(
                name=NAME,
                status=CheckStatus.SKIP,
                score=None,
                detail=f"{kind}: partial refusal, ambiguous",
                metrics={_AMBIGUOUS: 1.0},
            )
        passed, problem = kind is AnswerKind.REFUSED, "hallucinated answer"
    else:
        passed, problem = kind is not AnswerKind.REFUSED, "over-refusal"

    return CheckResult(
        name=NAME,
        status=CheckStatus.PASS if passed else CheckStatus.FAIL,
        score=1.0 if passed else 0.0,
        detail=str(kind) if passed else f"{kind}: {problem}",
    )


def is_ambiguous(result: CheckResult) -> bool:
    """Whether a result is an ambiguous partial, which reports must count separately (D42)."""
    return result.name == NAME and _AMBIGUOUS in result.metrics


def is_empty(result: CheckResult) -> bool:
    """Whether the answer was empty, which reports must count separately (D67)."""
    return result.name == NAME and _EMPTY in result.metrics
