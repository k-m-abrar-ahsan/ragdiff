"""Did the target retrieve the expected chunks? (PRD §8.1, D11, D12)"""

from ragdiff.adapters.base import TargetResponse
from ragdiff.checks.base import CheckResult, CheckStatus, skipped
from ragdiff.dataset.schema import GoldenCase


def check_retrieval(case: GoldenCase, response: TargetResponse, k: int) -> CheckResult:
    """Pass if any expected chunk is in the top `k` contexts.

    Also reports recall@k and mrr@k, the reciprocal rank of the first expected chunk. Both
    look only at the top k, so runs that return different numbers of chunks stay comparable.
    """
    name = f"hit@{k}"
    if not case.expected_chunk_ids:
        return skipped(name, "case has no expected_chunk_ids")
    if response.contexts is None:
        return skipped(name, "target response has no contexts field")

    expected = set(case.expected_chunk_ids)
    retrieved = [context.id for context in response.contexts]
    rank = next((i for i, chunk in enumerate(retrieved, start=1) if chunk in expected), None)
    hit = rank is not None and rank <= k

    wanted = ", ".join(dict.fromkeys(case.expected_chunk_ids))
    if not retrieved:
        detail = "target returned no contexts"
    elif rank is None:
        detail = f"expected {wanted}, not retrieved"
    elif hit:
        detail = f"found {retrieved[rank - 1]} at rank {rank}"
    else:
        detail = f"expected {wanted}, first found at rank {rank}, outside the top {k}"

    return CheckResult(
        name=name,
        status=CheckStatus.PASS if hit else CheckStatus.FAIL,
        score=1.0 if hit else 0.0,
        detail=detail,
        metrics={
            f"recall@{k}": len(expected.intersection(retrieved[:k])) / len(expected),
            f"mrr@{k}": 1 / rank if rank and hit else 0.0,
        },
    )
