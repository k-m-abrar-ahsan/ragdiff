from typing import Any

import pytest
from pydantic import ValidationError

from ragdiff.dataset.schema import CaseType, GoldenCase

PRD_EXAMPLE: dict[str, Any] = {
    "id": "rta-017",
    "question": "লাইসেন্স ছাড়া গাড়ি চালালে শাস্তি কী?",
    "lang": "bn",
    "type": "answerable",
    "expected_answer": "…",
    "expected_chunk_ids": ["sec-66"],
    "must_refuse": False,
    "pair_id": "license-penalty",
    "tags": ["penalty", "license"],
}


def make(**fields: Any) -> GoldenCase:
    return GoldenCase.model_validate({"id": "c1", "question": "Why?", **fields})


def test_prd_example_round_trips_unchanged() -> None:
    case = GoldenCase.model_validate(PRD_EXAMPLE)
    assert case.model_dump(mode="json") == PRD_EXAMPLE
    assert case.warnings() == []


def test_optional_field_defaults() -> None:
    assert make().model_dump() == {
        "id": "c1",
        "question": "Why?",
        "lang": "en",
        "type": CaseType.ANSWERABLE,
        "expected_answer": None,
        "expected_chunk_ids": [],
        "must_refuse": False,
        "pair_id": None,
        "tags": [],
    }


@pytest.mark.parametrize(
    ("case_type", "expected"),
    [("answerable", False), ("trick", False), ("unanswerable", True)],
)
def test_must_refuse_default_follows_type(case_type: str, expected: bool) -> None:
    assert make(type=case_type).must_refuse is expected


@pytest.mark.parametrize("case_type", list(CaseType))
@pytest.mark.parametrize("value", [True, False])
def test_explicit_must_refuse_wins_over_type(case_type: CaseType, value: bool) -> None:
    assert make(type=case_type, must_refuse=value).must_refuse is value


def test_unanswerable_without_must_refuse_warns() -> None:
    case = make(type="unanswerable", must_refuse=False)
    assert case.warnings() == ["type is 'unanswerable' but must_refuse is false"]


def test_unknown_field_warns_instead_of_failing() -> None:
    assert make(expected_anwser="typo").warnings() == ["unknown field 'expected_anwser'"]


@pytest.mark.parametrize("field", ["id", "question"])
def test_required_field_missing(field: str) -> None:
    data = {"id": "c1", "question": "Why?"}
    del data[field]
    with pytest.raises(ValidationError) as error:
        GoldenCase.model_validate(data)
    assert [e["loc"] for e in error.value.errors()] == [(field,)]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("id", "  "),
        ("question", ""),
        ("type", "maybe"),
        ("lang", "not a code"),
        ("must_refuse", None),
        ("expected_chunk_ids", "sec-66"),
        ("tags", [1]),
    ],
)
def test_invalid_value_names_the_field(field: str, value: Any) -> None:
    with pytest.raises(ValidationError) as error:
        make(**{field: value})
    assert {e["loc"][0] for e in error.value.errors()} == {field}


@pytest.mark.parametrize("lang", ["en", "bn", "bn-latn", "zh-Hant-TW"])
def test_language_codes_accepted(lang: str) -> None:
    assert make(lang=lang).lang == lang
