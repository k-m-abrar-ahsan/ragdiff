"""Match a quote against a chunk, and spot changed numbers and negations (D59-D66)."""

import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from rapidfuzz import fuzz

from ragdiff.config import CitationConfig
from ragdiff.lang.bn import compile_pattern

# "…" or "...", with or without brackets around it
_ELLIPSIS = re.compile(r"[\[(]?(?:…|\.{3,})[\])]?")

_GROUPED_NUMBER = re.compile(r"(?<![\d.,])\d{1,3}(?:,\d{2,3})+(?!\d)")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_PUNCTUATION = ".,;:!?।…\"'“”‘’()[]{}—–-"

_NEGATION = compile_pattern("না|নেই|নয়|নাই|নি|not|no|never|cannot|without|na|nei|nai|.+n['’]t")
# "যায়নি", but also ordinary words such as "পানি". Those are on both sides and cancel out.
_NEGATION_SUFFIX = compile_pattern(".+নি")


@dataclass(frozen=True)
class Word:
    """A word as written, and in the form used for matching."""

    original: str
    normal: str

    @property
    def bare(self) -> str:
        """The normal form without surrounding punctuation."""
        return self.normal.strip(_PUNCTUATION)


@dataclass
class QuoteMatch:
    """How well a quote matches. `problems` make it dishonest however high the score."""

    score: float = 1.0
    problems: list[str] = field(default_factory=list)
    changes: list[str] = field(default_factory=list)


class _Chunk:
    """A chunk's words joined with spaces, remembering where each word is."""

    def __init__(self, words: list[Word]) -> None:
        self.words = words
        self.text = " ".join(word.normal for word in words)
        self._spans: list[tuple[int, int]] = []
        start = 0
        for word in words:
            # Punctuation would distort how much of a word is inside a match.
            lead = len(word.normal) - len(word.normal.lstrip(_PUNCTUATION))
            self._spans.append((start + lead, start + lead + len(word.bare)))
            start += len(word.normal) + 1

    def span(self, start: int, end: int, *, exact: bool) -> list[Word]:
        """Return the words between two offsets, plus a negation right beside them.

        Words cut by an exact match are included. A fuzzy match can spill a few letters into
        the next word, so there a word needs more than half its letters inside.
        """
        inside = []
        for index, (first, last) in enumerate(self._spans):
            overlap = min(end, last) - max(start, first)
            if overlap > (0 if exact else (last - first) / 2):
                inside.append(index)
        if not inside:
            return []

        # "members may borrow" misquotes "members may borrow not", and Bangla puts its
        # negation last, so a quote that stops just short of one changes the meaning.
        left, right = inside[0], inside[-1]
        if left > 0 and self._is_joined_negation(left - 1, left - 1):
            left -= 1
        if right + 1 < len(self.words) and self._is_joined_negation(right + 1, right):
            right += 1
        return self.words[left : right + 1]

    def _is_joined_negation(self, index: int, before_gap: int) -> bool:
        """Whether a word is a negation, with no punctuation in the gap beside the span."""
        joined = self.words[before_gap].normal[-1] not in _PUNCTUATION
        return joined and _NEGATION.fullmatch(self.words[index].bare) is not None


def match_quote(
    quote: str, chunk: str, normalize: Callable[[str], str], config: CitationConfig
) -> QuoteMatch:
    """Match every piece of `quote` in `chunk`, in order. The score is the lowest of them."""
    source = _Chunk(_words(chunk, normalize))
    result = QuoteMatch()
    position = 0
    # Split first: normalizing turns a danda into ".", which could look like an ellipsis.
    for part in _ELLIPSIS.split(quote):
        piece = _words(part, normalize)
        if not any(word.bare for word in piece):
            continue
        position = _match_piece(piece, source, position, config, result)
    return result


def _match_piece(
    piece: list[Word], source: _Chunk, position: int, config: CitationConfig, result: QuoteMatch
) -> int:
    """Match one piece after `position`, add to `result`, and return where the match ended."""
    text = " ".join(word.normal for word in piece)

    first: tuple[list[str], list[Word], int] | None = None
    for start in _find(text, source.text, position):
        span = source.span(start, start + len(text), exact=True)
        problems = _problems(piece, span)
        if not problems:
            return start + len(text)
        first = first or (problems, span, start + len(text))
    if first is not None:
        problems, span, end = first
        result.problems += problems
        result.changes += _changes(span, piece)
        return end

    if config.method == "exact" or len(text) < config.min_fuzzy_length:
        result.score = 0.0
        return position

    rest = source.text[position:]
    if len(text) > len(rest):
        # partial_ratio would look for the chunk inside the quote, giving 100 to a whole
        # chunk with invented text added (D10).
        score, start, end = fuzz.ratio(text, rest), position, len(source.text)
    else:
        match = fuzz.partial_ratio_alignment(text, rest)
        if match is None:
            result.score = 0.0
            return position
        score, start, end = match.score, position + match.dest_start, position + match.dest_end
    span = source.span(start, end, exact=False)
    result.score = min(result.score, score / 100)
    result.problems += _problems(piece, span)
    result.changes += _changes(span, piece)
    return end


def _words(text: str, normalize: Callable[[str], str]) -> list[Word]:
    words = []
    for original in text.split():
        normal = _GROUPED_NUMBER.sub(lambda m: m[0].replace(",", ""), normalize(original))
        if normal:
            words.append(Word(original, normal.casefold()))
    return words


def _find(piece: str, text: str, position: int) -> Iterator[int]:
    """Find `piece`, but not inside a number: "50 taka" isn't in "150 taka"."""
    before = r"(?<!\d)(?<!\d[.,])" if piece[0].isdigit() else ""
    after = r"(?!\d|[.,]\d)" if piece[-1].isdigit() else ""
    pattern = re.compile(before + re.escape(piece) + after)
    return (match.start() for match in pattern.finditer(text, position))


def _problems(quote: list[Word], span: list[Word]) -> list[str]:
    problems = []
    remaining = iter(_numbers(span))
    for number in _numbers(quote):
        if number not in remaining:  # also moves past it, so order and repeats count
            problems.append(f"number {number} doesn't match the source")
            break
    if _negations(quote) != _negations(span):
        problems.append("negation doesn't match the source")
    return problems


def _numbers(words: list[Word]) -> list[str]:
    return _NUMBER.findall(" ".join(word.normal for word in words))


def _negations(words: list[Word]) -> int:
    return sum(
        bool(_NEGATION.fullmatch(word.bare) or _NEGATION_SUFFIX.fullmatch(word.bare))
        for word in words
    )


def _changes(span: list[Word], quote: list[Word]) -> list[str]:
    """Describe how the quote differs from the source, word by word, ignoring punctuation."""
    old = [word for word in span if word.bare]
    new = [word for word in quote if word.bare]
    matcher = SequenceMatcher(None, [w.bare for w in old], [w.bare for w in new], autojunk=False)
    changes = []
    for kind, i, j, k, m in matcher.get_opcodes():
        before, after = _show(old[i:j]), _show(new[k:m])
        if kind == "replace":
            changes.append(f"{before} → {after}")
        elif kind == "delete":
            changes.append(f"missing {before}")
        elif kind == "insert":
            changes.append(f"added {after}")
    return changes


def _show(words: list[Word]) -> str:
    return f'"{" ".join(word.original for word in words).strip(_PUNCTUATION)}"'
