"""Line breaks in sentence splitting (PRD D50)."""

import pytest

from ragdiff.lang.bn import BanglaLanguage
from ragdiff.lang.generic import GenericLanguage

bangla, generic = BanglaLanguage(), GenericLanguage()


def test_wrapped_pdf_paragraph_is_joined() -> None:
    text = (
        "পাঠাগারের কোনো সদস্য নির্ধারিত সময়ের\n"
        "মধ্যে বই ফেরত না দিলে তাকে প্রতিদিন\r\n"
        "  ৩ টাকা হারে বিলম্ব ফি দিতে হবে। তবে\n"
        "অসুস্থ সদস্যের ফি মওকুফ করা যাবে।\n"
    )
    assert bangla.split_sentences(text) == [
        "পাঠাগারের কোনো সদস্য নির্ধারিত সময়ের মধ্যে বই ফেরত না দিলে তাকে প্রতিদিন "
        "৩ টাকা হারে বিলম্ব ফি দিতে হবে।",
        "তবে অসুস্থ সদস্যের ফি মওকুফ করা যাবে।",
    ]


def test_wrapped_english_paragraph_is_joined() -> None:
    text = "A member who keeps a book\npast the due date pays\n3.5 taka a day. Others\ndo not."
    assert generic.split_sentences(text) == [
        "A member who keeps a book past the due date pays 3.5 taka a day.",
        "Others do not.",
    ]


def test_bullet_list_is_split() -> None:
    text = "সদস্যরা পারবেন:\n- ৪টি বই নিতে\n- ১৪ দিন রাখতে\n- কার্ড নবায়ন করতে"
    assert bangla.split_sentences(text) == [
        "সদস্যরা পারবেন:",
        "- ৪টি বই নিতে",
        "- ১৪ দিন রাখতে",
        "- কার্ড নবায়ন করতে",
    ]


def test_wrapped_bullet_item_is_joined() -> None:
    assert generic.split_sentences("- borrow up to\n  4 books\n- renew a card") == [
        "- borrow up to 4 books",
        "- renew a card",
    ]


@pytest.mark.parametrize(
    "marker", ["-", "•", "*", "১.", "1.", "1)", "১)", "12.", "(ক)", "(১)", "(a)", "(iv)"]
)
def test_list_marker_starts_a_sentence(marker: str) -> None:
    text = f"First thing\n{marker} second thing"
    for language in (bangla, generic):
        assert language.split_sentences(text) == ["First thing", f"{marker} second thing"]


@pytest.mark.parametrize(
    "start", ["-5 degrees", "*bold* word", "3.5 taka", "(fee) amount", "1990 it"]
)
def test_line_that_only_looks_like_a_list_item_is_joined(start: str) -> None:
    assert generic.split_sentences(f"It was\n{start}") == [f"It was {start}"]


@pytest.mark.parametrize("gap", ["\n\n", "\r\n\r\n", "\n \t\n", "\n\n\n"])
def test_blank_line_ends_a_sentence(gap: str) -> None:
    assert generic.split_sentences(f"First thing{gap}second thing") == [
        "First thing",
        "second thing",
    ]


@pytest.mark.parametrize("gap", ["\n", "\n\n"])
@pytest.mark.parametrize("heading", ["ধারা ৬৬।", "৬৬।", "(ক)", "Section 66.", "অধ্যায় ৩।\nধারা ৬৬।"])
def test_heading_still_merges_across_line_breaks(heading: str, gap: str) -> None:
    assert bangla.split_sentences(f"আগের কথা।\n\n{heading}{gap}বই ফেরত দিন। শেষ।") == [
        "আগের কথা।",
        f"{' '.join(heading.split())} বই ফেরত দিন।",
        "শেষ।",
    ]


def test_heading_line_without_a_terminator_merges() -> None:
    assert bangla.split_sentences("ধারা ৬৬\n\nবই ফেরত দিন।") == ["ধারা ৬৬ বই ফেরত দিন।"]


def test_bare_number_without_a_terminator_is_not_a_heading() -> None:
    assert generic.split_sentences("500\n\nPay at the desk.") == ["500", "Pay at the desk."]


def test_heading_at_the_end_is_kept() -> None:
    assert bangla.split_sentences("শেষ।\n\nধারা ৬৬।\n") == ["শেষ।", "ধারা ৬৬।"]


def test_danda_numbered_list_is_split() -> None:
    assert bangla.split_sentences("নিয়মগুলো হলো:\n১। ফি ৩ টাকা\n২। সময় ১৪ দিন") == [
        "নিয়মগুলো হলো:",
        "১। ফি ৩ টাকা",
        "২। সময় ১৪ দিন",
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("এটি বর্ণিত আছে ধারা\n৬৬। বই ফেরত দিন।", ["এটি বর্ণিত আছে ধারা ৬৬।", "বই ফেরত দিন।"]),
        ("দেখুন উপ-ধারা\n(১) অনুযায়ী ফি।", ["দেখুন উপ-ধারা (১) অনুযায়ী ফি।"]),
        (
            "This is covered by Section\n66. Pay now.",
            ["This is covered by Section 66.", "Pay now."],
        ),
    ],
)
def test_number_wrapped_after_a_heading_word_is_not_a_list_item(
    text: str, expected: list[str]
) -> None:
    assert bangla.split_sentences(text) == expected
