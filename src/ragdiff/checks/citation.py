"""Does every citation point at a retrieved chunk and quote it honestly? (PRD §8.2, D59-D62)"""

import re

from rapidfuzz import fuzz

from ragdiff.adapters.base import Citation, TargetResponse
from ragdiff.checks.base import CheckResult, CheckStatus, skipped
from ragdiff.config import CitationConfig
from ragdiff.dataset.schema import GoldenCase
from ragdiff.lang.registry import LanguageRegistry

NAME = "citation"

# "…" or "...", with or without brackets around it
_ELLIPSIS = re.compile(r"[\[(]?(?:…|\.{3,})[\])]?")


def check_citations(
    case: GoldenCase,
    response: TargetResponse,
    registry: LanguageRegistry,
    config: CitationConfig,
) -> CheckResult:
    """Pass if every cited chunk was retrieved and contains its quote.

    The score is the lowest match among the citations; `detail` lists them all.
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

    score = 0.0
    for chunk in chunks:
        # By script, since an English case may quote a Bangla chunk (D7).
        normalize = registry.for_text(quote + chunk, lang).normalize
        # Split first: normalizing turns a danda into ".", which could look like an ellipsis.
        pieces = [normalize(piece) for piece in _ELLIPSIS.split(quote)]
        pieces = [piece for piece in pieces if any(char.isalnum() for char in piece)]
        score = max(score, _match_in_order(pieces, normalize(chunk), config))

    if score > 0 and score * 100 >= config.threshold:
        return True, score, f"quote match {score:.2f}"
    return False, score, f"quote not found, match {score:.2f}"


def _match_in_order(pieces: list[str], chunk: str, config: CitationConfig) -> float:
    """Return the lowest score (0-1) of matching each piece after the one before it."""
    lowest = 1.0
    position = 0
    for piece in pieces:
        rest = chunk[position:]
        found = _find(piece, rest)
        if found is not None:
            position += found + len(piece)
            continue
        if config.method == "exact" or len(piece) < config.min_fuzzy_length:
            return 0.0
        if len(piece) > len(rest):
            # partial_ratio would look for the chunk inside the quote, giving 100 to a
            # whole chunk with invented text added (D10).
            lowest = min(lowest, fuzz.ratio(piece, rest) / 100)
            position = len(chunk)
            continue
        match = fuzz.partial_ratio_alignment(piece, rest)
        if match is None:
            return 0.0
        lowest = min(lowest, match.score / 100)
        position += match.dest_end
    return lowest


def _find(piece: str, text: str) -> int | None:
    """Find `piece` in `text`, but not inside a number: "50 taka" isn't in "150 taka"."""
    before = r"(?<!\d)(?<!\d[.,])" if piece[0].isdigit() else ""
    after = r"(?!\d|[.,]\d)" if piece[-1].isdigit() else ""
    match = re.search(before + re.escape(piece) + after, text)
    return match.start() if match else None
