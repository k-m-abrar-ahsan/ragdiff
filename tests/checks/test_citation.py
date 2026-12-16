import re
from typing import Any

import pytest

from ragdiff.adapters.base import Citation, Context, TargetResponse
from ragdiff.checks.base import CheckResult, CheckStatus
from ragdiff.checks.citation import check_citations
from ragdiff.config import CitationConfig
from ragdiff.dataset.schema import GoldenCase
from ragdiff.lang.registry import default_registry

PASS, FAIL, SKIP = CheckStatus.PASS, CheckStatus.FAIL, CheckStatus.SKIP
REGISTRY = default_registry()

EN = (
    "A member may borrow up to 4 books at once. Each book must be returned within 14 days. "
    "A late fee of 150 taka applies to every overdue book."
)
BN = (
    "একজন সদস্য একবারে সর্বোচ্চ ৪টি বই ধার নিতে পারেন। প্রতিটি বই ১৪ দিনের মধ্যে ফেরত দিতে হবে। "
    "দেরি হলে প্রতিদিন ১৫০ টাকা বিলম্ব ফি দিতে হবে।"
)
CONTEXTS = [Context(id="en", text=EN), Context(id="bn", text=BN)]


def check(
    *citations: tuple[str, str | None],
    lang: str = "en",
    contexts: list[Context] | None = CONTEXTS,
    **settings: Any,
) -> CheckResult:
    response = TargetResponse(
        answer="a",
        contexts=contexts,
        citations=[Citation(chunk_id=chunk, quote=quote) for chunk, quote in citations],
    )
    case = GoldenCase(id="c1", question="?", lang=lang)
    return check_citations(case, response, REGISTRY, CitationConfig(**settings))


# Skips


@pytest.mark.parametrize("citations", [None, []])
def test_skips_without_citations(citations: list[Citation] | None) -> None:
    response = TargetResponse(answer="a", contexts=CONTEXTS, citations=citations)
    result = check_citations(
        GoldenCase(id="c1", question="?"), response, REGISTRY, CitationConfig()
    )
    assert (result.name, result.status, result.score) == ("citation", SKIP, None)
    assert "citations" in result.detail


def test_skips_when_the_target_returns_no_contexts_field() -> None:
    result = check(("en", None), contexts=None)
    assert result.status is SKIP
    assert "contexts" in result.detail


# Chunk ids


def test_cited_chunk_must_be_retrieved() -> None:
    result = check(("other", None))
    assert (result.status, result.score) == (FAIL, 0.0)
    assert result.detail == "other: cited chunk not retrieved"


def test_empty_contexts_fail() -> None:
    assert check(("en", None), contexts=[]).status is FAIL


@pytest.mark.parametrize("quote", [None, "", "  ", "...", "…"])
def test_citation_without_quoted_text_only_checks_the_id(quote: str | None) -> None:
    result = check(("en", quote))
    assert (result.status, result.score) == (PASS, 1.0)
    assert result.detail == "en: retrieved, no quote"


def test_quote_must_be_in_the_cited_chunk_not_another_one() -> None:
    assert check(("bn", "Each book must be returned within 14 days")).status is FAIL


def test_quote_may_match_any_context_with_the_cited_id() -> None:
    contexts = [Context(id="x", text="Something else entirely."), Context(id="x", text=EN)]
    assert check(("x", "returned within 14 days"), contexts=contexts).status is PASS


# Fuzzy matching


def test_small_differences_are_tolerated() -> None:
    result = check(("en", "Each book must be return within 14 days."))
    assert result.status is PASS
    assert result.score is not None
    assert 0.9 <= result.score < 1.0


def test_invented_long_quote_fails() -> None:
    assert check(("en", "Members may renew their library cards online for free.")).status is FAIL


def test_threshold_is_inclusive_and_configurable() -> None:
    quote = ("en", "Each book must be return within 14 days.")
    score = check(quote).score
    assert score is not None
    assert check(quote, threshold=score * 100).status is PASS
    assert check(quote, threshold=score * 100 + 0.01).status is FAIL


def test_whole_chunk_plus_invented_text_fails() -> None:
    quote = EN + " Anyone who loses a book must also pay for a replacement and a fine."
    assert check(("en", quote)).status is FAIL


def test_exact_method_rejects_small_differences() -> None:
    assert check(("en", "must be returned within 14 days"), method="exact").status is PASS
    assert check(("en", "must be returned in 14 days"), method="exact").status is FAIL


# Short quotes


@pytest.mark.parametrize(
    "quote",
    [
        pytest.param("৬৬", id="number"),
        pytest.param("৫০ টাকা", id="inside-a-longer-number"),
        pytest.param("১৫ টাকা", id="nearly-right"),
        pytest.param("১৫", id="start-of-a-longer-number"),
    ],
)
def test_short_fake_quote_fails(quote: str) -> None:
    result = check(("bn", quote), lang="bn")
    assert (result.status, result.score) == (FAIL, 0.0)


@pytest.mark.parametrize("quote", ["১৫০ টাকা", "150 টাকা", "১৪ দিনের", "১৫০"])
def test_short_honest_quote_passes(quote: str) -> None:
    assert check(("bn", quote), lang="bn").status is PASS


def test_part_of_a_decimal_is_not_a_match() -> None:
    contexts = [Context(id="x", text="The fee is 3.5 taka, or 5,000 a year.")]
    assert check(("x", "5 taka"), contexts=contexts).status is FAIL
    assert check(("x", "is 3"), contexts=contexts).status is FAIL
    assert check(("x", "3.5 taka"), contexts=contexts).status is PASS
    assert check(("x", "or 5,000"), contexts=contexts).status is PASS


def test_minimum_fuzzy_length_is_configurable() -> None:
    quote = ("en", "lat fee of 150")  # 14 characters, one letter missing
    assert check(quote).status is FAIL
    assert check(quote, min_fuzzy_length=14).status is PASS


# Ellipses


@pytest.mark.parametrize("gap", ["…", "...", " ... ", " [...] ", "[…]", "....", " (…) "])
def test_elided_honest_quote_passes(gap: str) -> None:
    quote = f"A member may borrow up to 4 books{gap}returned within 14 days"
    assert check(("en", quote)).status is PASS


def test_elided_bangla_quote_passes() -> None:
    quote = "একজন সদস্য একবারে সর্বোচ্চ ৪টি বই … ১৪ দিনের মধ্যে ফেরত দিতে হবে … ১৫০ টাকা"
    assert check(("bn", quote), lang="bn").status is PASS


def test_leading_and_trailing_ellipses_are_ignored() -> None:
    assert check(("en", "...must be returned within 14 days...")).status is PASS


@pytest.mark.parametrize(
    "quote",
    [
        "Each book must be returned within 14 days ... A member may borrow up to 4 books",
        "150 taka ... 4 books",
    ],
)
def test_pieces_out_of_order_fail(quote: str) -> None:
    assert check(("en", quote)).status is FAIL


def test_every_piece_must_match() -> None:
    assert check(("en", "A member may borrow up to 4 books ... 99 taka")).status is FAIL
    assert check(("en", "A member may borrow ... and keep them for a whole year")).status is FAIL


def test_the_same_text_cannot_match_two_pieces() -> None:
    assert check(("en", "within 14 days ... within 14 days")).status is FAIL


# Normalization


@pytest.mark.parametrize("lang", ["bn", "en", "bn-latn"])
def test_bangla_quote_is_normalized_for_any_case_language(lang: str) -> None:
    quote = "প্রতিটি  বই 14 দিনের মধ্যে ফের\u200cত দিতে হবে।"
    assert check(("bn", quote), lang=lang).status is PASS


# Several citations


def test_one_bad_citation_fails_the_case_and_every_score_is_reported() -> None:
    result = check(("en", "returned within 14 days"), ("other", None), ("en", "66"))
    assert (result.status, result.score) == (FAIL, 0.0)
    assert result.detail == (
        "en: quote match 1.00; other: cited chunk not retrieved; "
        "en: quote not found, similarity 0.00"
    )


def test_case_score_is_the_lowest_match() -> None:
    result = check(
        ("en", "returned within 14 days"), ("en", "Each book must be return within 14 days.")
    )
    assert result.status is PASS
    assert result.score == check(("en", "Each book must be return within 14 days.")).score


def test_zero_threshold_does_not_pass_a_quote_that_was_not_found() -> None:
    assert check(("en", "66"), threshold=0).status is FAIL
    assert check(("en", "must be returned in 14 days"), threshold=0, method="exact").status is FAIL


# Altered quotes (D63-D66)

RULES_EN = (
    "A late fee of 150 taka applies to every overdue book. "
    "Members may not borrow reference books. The yearly fee is 1,500 taka."
)
RULES_BN = (
    "দেরি হলে প্রতিদিন ১৫০ টাকা বিলম্ব ফি দিতে হবে। সদস্যরা অভিধান ধার নিতে পারবেন না। "
    "বার্ষিক ফি ১,৫০০ টাকা। আগের বছরের ফি ফেরত দেওয়া যায়নি।"
)
RULES = [Context(id="en", text=RULES_EN), Context(id="bn", text=RULES_BN)]


@pytest.mark.parametrize(
    ("chunk", "quote", "change"),
    [
        ("en", "A late fee of 950 taka applies to every overdue book.", '"150" → "950"'),
        ("en", "A late fee of 1500 taka applies to every overdue book.", '"150" → "1500"'),
        ("bn", "দেরি হলে প্রতিদিন ৯৫০ টাকা বিলম্ব ফি দিতে হবে।", '"১৫০" → "৯৫০"'),
        ("bn", "সদস্যরা অভিধান ধার নিতে পারবেন।", 'missing "না"'),
    ],
)
def test_altered_quote_fails_and_shows_the_change(chunk: str, quote: str, change: str) -> None:
    result = check((chunk, quote), contexts=RULES)
    assert result.status is FAIL
    assert change in result.detail


@pytest.mark.parametrize(
    ("chunk", "quote"),
    [
        ("en", "A late fee of 150 taka aplies to every overdue book."),
        ("en", "Members may not borow reference books."),
        ("bn", "দেরি হলে প্রতিদিন ১৫০ টাকা বিলম ফি দিতে হবে।"),
        ("bn", "সদস্যরা অবিধান ধার নিতে পারবেন না।"),
    ],
)
def test_honest_quote_with_a_typo_passes_and_shows_it(chunk: str, quote: str) -> None:
    result = check((chunk, quote), contexts=RULES)
    assert result.status is PASS
    assert "→" in result.detail


def test_number_must_be_in_the_matched_text_not_elsewhere_in_the_chunk() -> None:
    quote = "A late fee of 1500 taka applies to every overdue book."
    assert "1,500" in RULES_EN
    assert check(("en", quote), contexts=RULES).status is FAIL


def test_every_repeated_number_counts() -> None:
    contexts = [Context(id="x", text="The fee rises from 150 taka to 950 taka after one month.")]
    quote = "The fee rises from 150 taka to 150 taka after one month."
    assert check(("x", quote), contexts=contexts).status is FAIL


@pytest.mark.parametrize("number", ["1,500", "1500", "১,৫০০", "১৫০০"])
@pytest.mark.parametrize("source", ["1,500", "1500", "১,৫০০", "১৫০০"])
def test_number_formats_are_equal(number: str, source: str) -> None:
    contexts = [Context(id="x", text=f"বার্ষিক সদস্য ফি {source} টাকা মাত্র।")]
    for quote in (f"{number} টাকা", f"বার্ষিক সদস্য ফি {number} টাকা মাত্র।"):
        result = check(("x", quote), contexts=contexts)
        assert (result.status, result.score) == (PASS, 1.0)
        assert "→" not in result.detail


def test_indian_number_grouping() -> None:
    contexts = [Context(id="x", text="The building cost 1,50,000 taka.")]
    assert check(("x", "cost 150000 taka"), contexts=contexts).status is PASS


@pytest.mark.parametrize(
    ("source", "quote"),
    [
        (
            "Members may not borrow reference books today.",
            "Members may borrow reference books today.",
        ),
        (
            "Members may borrow reference books today.",
            "Members may not borrow reference books today.",
        ),
        (
            "Members can't borrow reference books today.",
            "Members can borrow reference books today.",
        ),
        (
            "Entry is free without a membership card today.",
            "Entry is free with a membership card today.",
        ),
        ("Members never pay for reference books here.", "Members pay for reference books here."),
        ("আগের বছরের সদস্য ফি ফেরত দেওয়া যায়নি।", "আগের বছরের সদস্য ফি ফেরত দেওয়া যায়।"),
        ("এই পাঠাগারে অভিধান ধার দেওয়ার নিয়ম নেই।", "এই পাঠাগারে অভিধান ধার দেওয়ার নিয়ম আছে।"),
        ("Ei pathagare obhidhan dhar deya jabe na.", "Ei pathagare obhidhan dhar deya jabe."),
    ],
)
def test_added_or_removed_negation_fails(source: str, quote: str) -> None:
    assert check(("x", quote), contexts=[Context(id="x", text=source)]).status is FAIL


@pytest.mark.parametrize(
    ("source", "quote"),
    [
        (
            "Members cannot borrow reference books today.",
            "Members can not borrow reference books today.",
        ),
        (
            "Members don't pay for reference books here.",
            "Members do not pay for reference books here.",
        ),
        ("আগের বছরের সদস্য ফি ফেরত দেওয়া যায়নি।", "আগের বছরের সদস্য ফি ফেরত দেওয়া যায় নি।"),
    ],
)
def test_other_spelling_of_the_same_negation_passes(source: str, quote: str) -> None:
    settings = {"threshold": 85}
    assert check(("x", quote), contexts=[Context(id="x", text=source)], **settings).status is PASS


@pytest.mark.parametrize("quote", ["নিতে পারবেন", "সদস্যরা অভিধান ধার নিতে পারবেন", "দেওয়া যায়"])
def test_quote_that_stops_just_before_the_negation_fails(quote: str) -> None:
    assert check(("bn", quote), contexts=RULES).status is FAIL


def test_quote_that_starts_just_after_the_negation_fails() -> None:
    assert check(("en", "borrow reference books"), contexts=RULES).status is FAIL


def test_negation_in_the_next_sentence_does_not_count() -> None:
    contexts = [Context(id="x", text="The library is open on Friday. No books are lent.")]
    assert check(("x", "The library is open on Friday"), contexts=contexts).status is PASS


def test_a_later_clean_occurrence_is_enough() -> None:
    contexts = [Context(id="x", text="Guests may not borrow books. Members may borrow books.")]
    assert check(("x", "borrow books"), contexts=contexts).status is PASS


def test_ordinary_words_ending_like_a_negation_cancel_out() -> None:
    # "পানি" (water) and "কোম্পানি" (company) end in -নি but are on both sides.
    source = "কোম্পানি প্রতিদিন পাঠাগারে খাবার পানি সরবরাহ করে।"
    contexts = [Context(id="x", text=source)]
    assert check(("x", source), contexts=contexts).status is PASS
    assert check(("x", source.replace("সরবরাহ", "সরবরা")), contexts=contexts).status is PASS
    # Nor does such a word count when it merely follows the quote.
    assert check(("x", "পাঠাগারে খাবার"), contexts=contexts).status is PASS


@pytest.mark.parametrize("quote", ["a late fee", "A LATE FEE", "a late fee of 150 Taka applies"])
def test_case_is_ignored(quote: str) -> None:
    result = check(("en", quote), contexts=RULES)
    assert (result.status, result.score) == (PASS, 1.0)
    assert result.detail == "en: quote match 1.00"


def test_diff_shows_original_words() -> None:
    contexts = [Context(id="x", text="Members of the Library may borrow up to ৪ books at once.")]
    result = check(
        ("x", "Members of the Libary may borrow up to ৪ big books at once."), contexts=contexts
    )
    assert '"Library" → "Libary"' in result.detail
    assert 'added "big"' in result.detail


def test_known_limitation_prefix_negation_passes_but_is_shown() -> None:
    source = "এই পাঠাগারের পুরোনো সদস্য কার্ডটি এখন সম্পূর্ণ বৈধ বলে গণ্য হবে।"
    result = check(("x", source.replace("বৈধ", "অবৈধ")), contexts=[Context(id="x", text=source)])
    assert result.status is PASS
    assert '"বৈধ" → "অবৈধ"' in result.detail


@pytest.mark.parametrize(
    ("chunk", "quote"),
    [
        ("The late fee for each book is 50 taka per day.", "late fee for each book is 500 taka"),
        ("Members may not borrow any reference books.", "Members may borrow any reference books"),
        ("প্রতিদিন ৩ টাকা বিলম্ব ফি দিতে হয়।", "প্রতিদিন ৩০ টাকা বিলম্ব ফি দিতে হয়"),
    ],
)
def test_hard_rule_failure_scores_zero_and_keeps_the_similarity(chunk: str, quote: str) -> None:
    case = GoldenCase(id="c1", question="?")
    response = TargetResponse(
        answer="a",
        contexts=[Context(id="a", text=chunk)],
        citations=[Citation(chunk_id="a", quote=quote)],
    )
    result = check_citations(case, response, default_registry(), CitationConfig())
    assert (result.status, result.score) == (CheckStatus.FAIL, 0.0)
    assert "doesn't match the source" in result.detail
    similarity = re.search(r"similarity (\d\.\d\d)", result.detail)
    assert similarity is not None and float(similarity[1]) > 0.8


def test_quote_that_is_only_dissimilar_keeps_its_score() -> None:
    result = check(("en", "Each book should come back inside 14 days, please."))
    assert result.status is FAIL
    assert result.score is not None and 0 < result.score < 0.9
    assert "quote not found, similarity 0." in result.detail
