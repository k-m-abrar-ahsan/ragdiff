import pytest

from ragdiff.lang.generic import GenericLanguage

generic = GenericLanguage()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", ""),
        (" \n\t ", ""),
        ("  a \n\t b\u00a0c ", "a b c"),
        ("cafe\u0301", "caf\u00e9"),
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


@pytest.mark.parametrize(
    "abbreviation",
    "Dr. Mr. Mrs. Ms. No. Sec. Art. Govt. e.g. i.e. etc. vs.".split(),
)
def test_abbreviation_does_not_end_a_sentence(abbreviation: str) -> None:
    text = f"See {abbreviation} 66 here."
    assert generic.split_sentences(f"{text} Done.") == [text, "Done."]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("E.g. this one. End.", ["E.g. this one.", "End."], id="capitalised"),
        pytest.param("Books (maps, etc.) are free.", ["Books (maps, etc.) are free."], id="closer"),
        pytest.param("Under no. 5 it is.", ["Under no. 5 it is."], id="lowercase-no"),
        pytest.param("No. You may not.", ["No.", "You may not."], id="answer-no"),
        pytest.param("I like art. You too?", ["I like art.", "You too?"], id="ordinary-word"),
        pytest.param("Use vs.? Yes.", ["Use vs.?", "Yes."], id="other-terminator-follows"),
    ],
)
def test_abbreviation_in_context(text: str, expected: list[str]) -> None:
    assert generic.split_sentences(text) == expected


@pytest.mark.parametrize("marker", ["3.", "3.1.", "(a).", "(iv).", "66. (1)."])
def test_marker_merges_with_the_following_sentence(marker: str) -> None:
    text = f"Before. {marker} Return the book. After."
    assert generic.split_sentences(text) == ["Before.", f"{marker} Return the book.", "After."]


def test_extra_abbreviations_extend_the_builtin_ones() -> None:
    language = GenericLanguage(extra_abbreviations=["Prof."])
    assert language.split_sentences("Prof. Roy met Dr. Das.") == ["Prof. Roy met Dr. Das."]
