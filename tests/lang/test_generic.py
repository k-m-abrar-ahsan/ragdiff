import pytest

from ragdiff.lang.generic import GenericLanguage

generic = GenericLanguage()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", ""),
        (" \n\t ", ""),
        ("  a \n\t b c ", "a b c"),
        ("café", "café"),
        ("Keep CASE, punctuation!", "Keep CASE, punctuation!"),
    ],
)
def test_normalize(text: str, expected: str) -> None:
    assert generic.normalize(text) == expected
    assert generic.normalize(expected) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", []),
        ("  \n", []),
        ("No terminator", ["No terminator"]),
        ("One. Two? Three!", ["One.", "Two?", "Three!"]),
        ("First line.\nSecond line.  ", ["First line.", "Second line."]),
        ("Really?! Yes...", ["Really?!", "Yes..."]),
        ("It costs 3.5 taka. See example.com now.", ["It costs 3.5 taka.", "See example.com now."]),
        ('He said "stop." Then left.', ['He said "stop."', "Then left."]),
        ("Done. trailing words", ["Done.", "trailing words"]),
    ],
)
def test_split_sentences(text: str, expected: list[str]) -> None:
    assert generic.split_sentences(text) == expected
