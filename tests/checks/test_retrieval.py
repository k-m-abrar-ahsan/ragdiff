import pytest

from ragdiff.adapters.base import Context, TargetResponse
from ragdiff.checks.base import CheckStatus
from ragdiff.checks.retrieval import check_retrieval
from ragdiff.dataset.schema import GoldenCase

PASS, FAIL, SKIP = CheckStatus.PASS, CheckStatus.FAIL, CheckStatus.SKIP


def case(*expected: str) -> GoldenCase:
    return GoldenCase(id="c1", question="?", expected_chunk_ids=list(expected))


def response(*ids: str) -> TargetResponse:
    return TargetResponse(answer="a", contexts=[Context(id=i, text="t") for i in ids])


@pytest.mark.parametrize(
    ("expected", "retrieved", "status", "recall", "mrr"),
    [
        pytest.param(["a"], ["a", "b", "c"], PASS, 1.0, 1.0, id="first"),
        pytest.param(["a"], ["b", "a", "c"], PASS, 1.0, 1 / 2, id="second"),
        pytest.param(["a"], ["b", "c", "a"], PASS, 1.0, 1 / 3, id="last-inside-k"),
        pytest.param(["a"], ["b", "c", "d", "a"], FAIL, 0.0, 0.0, id="just-outside-k"),
        pytest.param(["a"], ["b", "c"], FAIL, 0.0, 0.0, id="never-retrieved"),
        pytest.param(["a", "b"], ["b", "x", "y", "a"], PASS, 0.5, 1.0, id="some-expected"),
        pytest.param(["a", "b"], ["x", "b", "a"], PASS, 1.0, 1 / 2, id="all-expected"),
        pytest.param(["a", "a"], ["a"], PASS, 1.0, 1.0, id="duplicate-expected-id"),
        pytest.param(["a", "b"], ["a", "a", "a"], PASS, 0.5, 1.0, id="duplicate-retrieved-id"),
        pytest.param(["a"], [], FAIL, 0.0, 0.0, id="nothing-retrieved"),
    ],
)
def test_hit_recall_and_mrr(
    expected: list[str], retrieved: list[str], status: CheckStatus, recall: float, mrr: float
) -> None:
    result = check_retrieval(case(*expected), response(*retrieved), k=3)
    assert result.name == "hit@3"
    assert result.status is status
    assert result.score == (1.0 if status is PASS else 0.0)
    assert result.metrics == pytest.approx({"recall@3": recall, "mrr@3": mrr})


def test_skips_without_expected_chunks() -> None:
    result = check_retrieval(case(), response("a"), k=3)
    assert (result.status, result.score, result.metrics) == (SKIP, None, {})
    assert "expected_chunk_ids" in result.detail


def test_skips_when_the_target_returns_no_contexts_field() -> None:
    result = check_retrieval(case("a"), TargetResponse(answer="a"), k=3)
    assert (result.status, result.score, result.metrics) == (SKIP, None, {})
    assert "contexts" in result.detail


def test_empty_contexts_fail_instead_of_skipping() -> None:
    result = check_retrieval(case("a"), response(), k=3)
    assert result.status is FAIL
    assert result.detail == "target returned no contexts"


def test_detail_says_where_the_chunk_was_found() -> None:
    assert check_retrieval(case("a"), response("b", "a"), k=3).detail == "found a at rank 2"


def test_detail_explains_a_miss() -> None:
    near = check_retrieval(case("a"), response("b", "c", "d", "a"), k=3)
    assert near.detail == "expected a, first found at rank 4, outside the top 3"
    missing = check_retrieval(case("a", "z"), response("b"), k=3)
    assert missing.detail == "expected a, z, not retrieved"


def test_result_has_the_documented_shape() -> None:
    result = check_retrieval(case("a"), response("a"), k=5)
    assert result.model_dump(mode="json") == {
        "name": "hit@5",
        "status": "pass",
        "score": 1.0,
        "detail": "found a at rank 1",
        "metrics": {"recall@5": 1.0, "mrr@5": 1.0},
    }
