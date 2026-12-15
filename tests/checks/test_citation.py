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
        "en: quote match 1.00; other: cited chunk not retrieved; en: quote not found, match 0.00"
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
