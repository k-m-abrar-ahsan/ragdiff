import pytest

from ragdiff.adapters.base import TargetResponse
from ragdiff.checks.base import CheckResult, CheckStatus
from ragdiff.checks.refusal import check_refusal, is_ambiguous, is_empty
from ragdiff.dataset.schema import GoldenCase
from ragdiff.lang.refusals import RefusalClassifier
from ragdiff.lang.registry import default_registry

PASS, FAIL, SKIP = CheckStatus.PASS, CheckStatus.FAIL, CheckStatus.SKIP
REGISTRY = default_registry()

REFUSED = {"en": "It is not mentioned.", "bn": "উল্লেখ নেই।", "bn-latn": "Ullekh nei."}
ANSWERED = {"en": "The fee is 3 taka.", "bn": "ফি ৩ টাকা।", "bn-latn": "Fee 3 taka."}


def check(answer: str, *, must_refuse: bool, lang: str = "en") -> CheckResult:
    case = GoldenCase(id="c1", question="?", lang=lang, must_refuse=must_refuse)
    classifier = RefusalClassifier.build(REGISTRY, lang)
    return check_refusal(case, TargetResponse(answer=answer), classifier)


@pytest.mark.parametrize("lang", ["en", "bn", "bn-latn"])
@pytest.mark.parametrize(
    ("must_refuse", "kind", "status", "score", "detail"),
    [
        (False, "refused", FAIL, 0.0, "refused: over-refusal"),
        (False, "answered", PASS, 1.0, "answered"),
        (False, "partial", PASS, 1.0, "partial"),
        (True, "refused", PASS, 1.0, "refused"),
        (True, "answered", FAIL, 0.0, "answered: hallucinated answer"),
        (True, "partial", SKIP, None, "partial: partial refusal, ambiguous"),
    ],
)
def test_outcomes(
    lang: str, must_refuse: bool, kind: str, status: CheckStatus, score: float | None, detail: str
) -> None:
    answer = {
        "refused": REFUSED[lang],
        "answered": ANSWERED[lang],
        "partial": f"{ANSWERED[lang]} {REFUSED[lang]}",
    }[kind]
    result = check(answer, must_refuse=must_refuse, lang=lang)
    assert result.name == "refusal"
    assert (result.status, result.score, result.detail) == (status, score, detail)


@pytest.mark.parametrize(
    ("lang", "answer"),
    [
        ("en", "The fee is 3 taka per day. The payment method is not mentioned."),
        ("bn", "ফি ৩ টাকা। তবে পরিশোধের পদ্ধতি উল্লেখ নেই।"),
    ],
)
def test_partly_answered_question_is_not_an_over_refusal(lang: str, answer: str) -> None:
    assert check(answer, must_refuse=False, lang=lang).status is PASS


def test_only_ambiguous_partials_are_flagged_for_the_report() -> None:
    partial = f"{ANSWERED['en']} {REFUSED['en']}"
    assert is_ambiguous(check(partial, must_refuse=True))
    assert not is_ambiguous(check(partial, must_refuse=False))
    assert not is_ambiguous(check(REFUSED["en"], must_refuse=True))


def test_ambiguity_survives_storage() -> None:
    result = check(f"{ANSWERED['en']} {REFUSED['en']}", must_refuse=True)
    assert is_ambiguous(CheckResult.model_validate_json(result.model_dump_json()))


def test_other_skipped_checks_are_not_ambiguous() -> None:
    other = CheckResult(name="citation", status=SKIP, score=None, detail="no citations")
    assert not is_ambiguous(other)


def test_unanswerable_case_must_refuse_by_default() -> None:
    case = GoldenCase.model_validate({"id": "c1", "question": "?", "type": "unanswerable"})
    classifier = RefusalClassifier.build(REGISTRY, "en")
    assert check_refusal(case, TargetResponse(answer="It is 5."), classifier).status is FAIL


@pytest.mark.parametrize("must_refuse", [True, False])
@pytest.mark.parametrize("answer", ["", "  \n\t ", "\u200b", "...", "।"])
def test_empty_answer_fails_either_way(answer: str, must_refuse: bool) -> None:
    result = check(answer, must_refuse=must_refuse)
    assert (result.status, result.score, result.detail) == (FAIL, 0.0, "empty answer")
    assert is_empty(CheckResult.model_validate_json(result.model_dump_json()))
    assert not is_ambiguous(result)


def test_other_failures_are_not_counted_as_empty() -> None:
    assert not is_empty(check(ANSWERED["en"], must_refuse=True))
    assert not is_empty(check(REFUSED["en"], must_refuse=False))


@pytest.mark.parametrize(
    ("lang", "answer"), [("bn", "দুঃখিত।"), ("en", "Sorry, please contact the office.")]
)
def test_boilerplate_only_answer_is_a_refusal(lang: str, answer: str) -> None:
    assert check(answer, must_refuse=True, lang=lang).status is PASS
    assert check(answer, must_refuse=False, lang=lang).detail == "refused: over-refusal"
