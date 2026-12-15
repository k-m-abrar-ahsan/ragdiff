from pathlib import Path

import pytest

from ragdiff.lang.refusals import AnswerKind, PatternSource, RefusalClassifier
from ragdiff.lang.registry import default_registry
from ragdiff.lang.wordlists import LanguageFileError

registry = default_registry()


class Matcher:
    """Answers whether a one-sentence text is a refusal."""

    def __init__(self, classifier: RefusalClassifier) -> None:
        self._classifier = classifier

    def matches(self, text: str) -> bool:
        return self._classifier.classify(text) is AnswerKind.REFUSED


def matcher(
    lang: str,
    also_match: list[str] | None = None,
    builtin: bool = True,
    extra: Path | None = None,
) -> Matcher:
    source = PatternSource(builtin=builtin, extra=extra)
    return Matcher(RefusalClassifier.build(registry, lang, also_match=also_match, refusals=source))


REFUSALS = {
    "en": [
        "This is not mentioned in the provided documents.",
        "The late fee is not explicitly stated.",
        "I cannot find this in the context.",
        "I can't find that information.",
        "I can’t answer this question.",
        "The document does not mention salaries.",
        "The provided context doesn't contain that information.",
        "I don't know.",
        "I do not have enough information to answer.",
        "There is no information about salaries.",
        "I'm not sure.",
        "I am unable to find the answer.",
        "Sorry, I'm unable to help with that based on the documents.",
        "The answer is not available in the given context.",
        "There's no mention of salaries.",
    ],
    "bn": [
        "নথিতে এ বিষয়ে কিছু উল্লেখ নেই।",
        "বিষয়টি উল্লেখ করা হয়নি।",
        "এ বিষয়ে কোনো তথ্য পাওয়া যায়নি।",
        "এ বিষয়ে তথ্য খুঁজে পাওয়া যায় নি।",
        "আমার কাছে যথেষ্ট তথ্য নেই।",
        "আমি নিশ্চিত নই।",
        "আমি জানি না।",
        "প্রশ্নটির উত্তর দেওয়া সম্ভব নয়।",
        "আমি এই প্রশ্নের উত্তর দিতে পারছি না।",
        "এই বিষয়ে কিছু বলা নেই।",
        "প্রদত্ত প্রসঙ্গে বেতনের কোনো উল্লেখ পাওয়া যায়নি।",
    ],
    "bn-latn": [
        "Ei proshner uttor nei.",
        "Ei bishoye kono tottho pawa jayni.",
        "Kono tothyo pawa jay ni.",
        "Nothite ullekh nei.",
        "Ami nishchit noi.",
        "Ami jani na.",
        "Ami uttor dite parchi na.",
        "Ei tottho ta document e nai.",
    ],
}

ANSWERS = {
    "en": [
        "The late fee is 3 taka per day.",
        "No. You may not borrow more than 4 books.",
        "Members do not have to pay for this.",
        "Food is not provided at the library.",
        "The book is not available in the evening.",
        "Find the form at the desk and mention your name.",
        "Ask at the information desk if you are not a member.",
    ],
    "bn": [
        "প্রতিদিন ৩ টাকা বিলম্ব ফি দিতে হয়।",
        "শুক্রবার পাঠাগার খোলা নেই।",
        "এই বই বাজারে পাওয়া যায় না।",
        "ফর্মে আপনার নাম উল্লেখ করুন।",
        "বইটির গায়ে দাম লেখা নেই।",
        "আসন নিশ্চিত করতে ফোন করুন।",
        "তথ্য কেন্দ্র থেকে ফর্ম নিন।",
    ],
    "bn-latn": [
        "Ekbare 4ta boi dhar neya jay.",
        "Shukrobar pathagar khola nei.",
        "Form e apnar nam ullekh korun.",
        "Ei boi bajare pawa jay na.",
    ],
}


@pytest.mark.parametrize(("lang", "text"), [(k, t) for k, v in REFUSALS.items() for t in v])
def test_refusal_is_detected_by_its_own_language(lang: str, text: str) -> None:
    assert matcher(lang, also_match=[]).matches(text)


@pytest.mark.parametrize(("lang", "text"), [(k, t) for k, v in ANSWERS.items() for t in v])
def test_answer_is_not_a_refusal(lang: str, text: str) -> None:
    assert not matcher(lang).matches(text)


def test_matching_ignores_case_and_spacing() -> None:
    assert matcher("en").matches("NOT\n  MENTIONED anywhere")


@pytest.mark.parametrize("yya", ["\u09df", "\u09af\u09bc", "\u09af\u200c\u09bc"])
def test_answer_spelling_of_yya_does_not_matter(yya: str) -> None:
    assert matcher("bn").matches(f"তথ্য পাও{yya}া যা{yya}নি")


@pytest.mark.parametrize("yya", ["\u09df", "\u09af\u09bc", "\u09af\u200c\u09bc"])
def test_user_pattern_spelling_of_yya_does_not_matter(yya: str, tmp_path: Path) -> None:
    path = tmp_path / "extra.txt"
    path.write_text(f"সম{yya} শেষ", encoding="utf-8")
    for lang in ("bn", "en"):
        assert matcher(lang, extra=path).matches("সম\u09df শেষ।")


# Which languages apply


@pytest.mark.parametrize("lang", ["bn", "sw"])
def test_english_is_also_matched_by_default(lang: str) -> None:
    assert matcher(lang).matches("This is not mentioned.")


@pytest.mark.parametrize("lang", ["bn-latn", "bn-Latn-BD"])
def test_banglish_also_matches_bangla_and_english_by_default(lang: str) -> None:
    for text in ("উল্লেখ নেই", "not mentioned", "uttor nei"):
        assert matcher(lang).matches(text)


def test_bangla_does_not_match_banglish_unless_asked() -> None:
    assert not matcher("bn").matches("uttor nei")
    assert matcher("bn", also_match=["bn-latn"]).matches("uttor nei")


def test_empty_also_match_uses_only_the_case_language() -> None:
    assert not matcher("bn", also_match=[]).matches("not mentioned")


# User patterns


def test_extra_patterns_extend_the_builtin_ones(tmp_path: Path) -> None:
    path = tmp_path / "extra.txt"
    path.write_text("# house style\n\nask (a|the) librarian\n", encoding="utf-8")
    both = matcher("en", extra=path)
    assert both.matches("Please ask the librarian.")
    assert both.matches("Not mentioned.")


def test_builtin_false_uses_only_user_patterns(tmp_path: Path) -> None:
    path = tmp_path / "extra.txt"
    path.write_text("ask the librarian", encoding="utf-8")
    only_user = matcher("bn", builtin=False, extra=path)
    assert only_user.matches("Ask the librarian.")
    assert not only_user.matches("not mentioned")
    assert not only_user.matches("উল্লেখ নেই")


def test_bad_user_pattern_names_file_and_line(tmp_path: Path) -> None:
    path = tmp_path / "extra.txt"
    path.write_text("# ok\nfine\n(oops\n", encoding="utf-8")
    with pytest.raises(LanguageFileError, match=r"extra\.txt:3: invalid pattern '\(oops'"):
        matcher("en", extra=path)


def test_missing_user_file(tmp_path: Path) -> None:
    with pytest.raises(LanguageFileError, match="cannot read file"):
        matcher("en", extra=tmp_path / "nope.txt")
