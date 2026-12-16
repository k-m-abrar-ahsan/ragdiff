"""Does every citation point at a retrieved chunk and quote it honestly? (PRD §8.2, D59-D66)"""

from ragdiff.adapters.base import Citation, TargetResponse
from ragdiff.checks.base import CheckResult, CheckStatus, skipped
from ragdiff.checks.quotes import QuoteMatch, match_quote
from ragdiff.config import CitationConfig
from ragdiff.dataset.schema import GoldenCase
from ragdiff.lang.registry import LanguageRegistry

NAME = "citation"


def check_citations(
    case: GoldenCase,
    response: TargetResponse,
    registry: LanguageRegistry,
    config: CitationConfig,
) -> CheckResult:
    """Pass if every cited chunk was retrieved and contains its quote.

    The score is the lowest match among the citations; `detail` lists them all. A citation
    that breaks a hard rule (chunk not retrieved, number or negation changed) scores 0, and
    its detail keeps the similarity (D94).
    """
    if not response.citations:
        return skipped(NAME, "target returned no citations")
    if response.contexts is None:
        return skipped(NAME, "target response has no contexts field")

    scores = []
    details = []
    passed = True
    for citation in response.citations:
        chunks = [c.text for c in response.contexts if c.id == citation.chunk_id]
        ok, score, detail = _check_one(citation, chunks, case.lang, registry, config)
        passed = passed and ok
        scores.append(score)
        details.append(f"{citation.chunk_id}: {detail}")

    return CheckResult(
        name=NAME,
        status=CheckStatus.PASS if passed else CheckStatus.FAIL,
        score=min(scores),
        detail="; ".join(details),
    )


def _check_one(
    citation: Citation,
    chunks: list[str],
    lang: str,
    registry: LanguageRegistry,
    config: CitationConfig,
) -> tuple[bool, float, str]:
    if not chunks:
        return False, 0.0, "cited chunk not retrieved"

    quote = citation.quote or ""
    if not any(char.isalnum() for char in quote):
        return True, 1.0, "retrieved, no quote"

    def is_good(match: QuoteMatch) -> bool:
        return match.score > 0 and match.score * 100 >= config.threshold

    matches = []
    for chunk in chunks:
        # By script, since an English case may quote a Bangla chunk (D7).
        normalize = registry.for_text(quote + chunk, lang).normalize
        matches.append(match_quote(quote, chunk, normalize, config))
    best = max(matches, key=lambda match: (is_good(match) and not match.problems, match.score))

    changes = f" ({', '.join(best.changes)})" if best.changes else ""
    similarity = f"similarity {best.score:.2f}{changes}"
    found = "quote altered" if is_good(best) else "quote not found"
    if best.problems:
        return False, 0.0, f"{found}, {', '.join(best.problems)}, {similarity}"
    if not is_good(best):
        return False, best.score, f"{found}, {similarity}"
    return True, best.score, f"quote match {best.score:.2f}{changes}"
