"""Sentence splitting shared by the language implementations (PRD D9, D33-D37, D50, D53)."""

import re
from collections.abc import Callable, Iterable

_OPENERS = "\"'“‘(["
_CLOSERS = "\"'”’)]"
_CLOSERS_PATTERN = f"[{re.escape(_CLOSERS)}]*"

# `.?!` end a sentence only before whitespace or the end of the text, so "3.5" and
# "example.com" stay whole. A danda is never part of a word, so it always does.
LATIN_BOUNDARY = re.compile(rf"[.?!]+{_CLOSERS_PATTERN}(?=\s|$)")
DANDA_BOUNDARY = re.compile(rf"[.?!]*।[.?!।]*{_CLOSERS_PATTERN}|{LATIN_BOUNDARY.pattern}")

_NUMBER = r"\d{1,4}(?:\.\d{1,3})*[^\W\d_]?(?:\(\w{1,4}\))*"  # 66, 3.1, ৬৬ক, 66(1)
_PARENS = r"(?:\(\w{1,4}\))+"  # (ক), (1)(a)
_LETTER = r"(?:[ivx]{1,5}|[^\W\d_])"  # IV, A, ক
_END = r"\s*[.।]"

# A line starting like this is a list item: "- x", "•x", "১. x", "১। x", "1) x", "(ক) x", "(iv) x"
_LIST_ITEM = re.compile(
    r"(?:[-*]\s|•|\d{1,3}(?:[.)]\s|।)|\((?:\d{1,3}|[ivx]{1,5}|[^\W\d_])\))", re.IGNORECASE
)

# Abbreviations that are also ordinary words, and so only count before a number.
_NUMBER_ONLY = {"no."}


class SentenceSplitter:
    """Splits text at a boundary pattern, except after abbreviations and bare headings."""

    def __init__(
        self,
        boundary: re.Pattern[str],
        abbreviations: Iterable[str],
        headings: Iterable[str],
        normalize: Callable[[str], str],
    ) -> None:
        self._boundary = boundary
        self._normalize = normalize

        known = {normalize(item) for item in abbreviations}
        self._number_only = {item for item in known if item.lower() in _NUMBER_ONLY}
        self._abbreviations = known - self._number_only
        self._number_only |= {item.lower() for item in self._number_only}
        self._max_parts = max((item.count(".") for item in known), default=1)

        keywords = [normalize(item) for item in headings]
        # "Q." isn't an abbreviation, but must not split from its number in "Q. 5."
        self._number_only |= {word for word in keywords if word.endswith(".")}
        self._heading, self._open_heading = _heading_patterns(keywords)
        self._ends_in_keyword = re.compile(
            rf"(?:.*[\s(])?(?:{_alternatives(keywords)})\.?", re.IGNORECASE
        )

    def split(self, text: str) -> list[str]:
        """Return the sentences of `text`.

        Lines are joined with a space, since text from PDFs breaks mid-sentence. Only a blank
        line or the start of a list item ends a sentence. Other characters are unchanged.
        """
        sentences: list[str] = []
        heading = ""
        for block in self._blocks(text):
            found, rest = self._split_block(block)
            if rest and not self._is_heading_line(rest):
                found.append(rest)
                rest = ""
            if found:
                sentences += [heading + found[0], *found[1:]]
                heading = ""
            if rest:
                heading += f"{rest} "
        return [*sentences, heading.strip()] if heading else sentences

    def _blocks(self, text: str) -> list[str]:
        """Join wrapped lines, starting a new block at blank lines and list items."""
        blocks: list[list[str]] = [[]]
        for line in re.split(r"\r?\n", text):
            line = line.strip()
            if not line or self._is_list_item(line, blocks[-1]):
                blocks.append([])
            if line:
                blocks[-1].append(line)
        return [" ".join(lines) for lines in blocks if lines]

    def _is_list_item(self, line: str, previous: list[str]) -> bool:
        if not _LIST_ITEM.match(line):
            return False
        # A number after "ধারা" or "Section" is a wrapped heading, not a list item.
        wrapped = previous and self._ends_in_keyword.fullmatch(self._normalize(previous[-1]))
        return line[0] in "-*•" or not wrapped

    def _split_block(self, block: str) -> tuple[list[str], str]:
        """Split text that has no line breaks. Also return what follows the last sentence."""
        sentences = []
        start = 0
        for match in self._boundary.finditer(block):
            is_single_dot = match[0].rstrip(_CLOSERS) == "."
            if is_single_dot and self._is_abbreviation(
                block[start : match.start() + 1], block[match.end() :]
            ):
                continue
            sentence = block[start : match.end()].strip()
            if self._heading.fullmatch(self._normalize(sentence)):
                continue  # keep `start`, so the heading joins the next sentence
            sentences.append(sentence)
            start = match.end()
        return sentences, block[start:].strip()

    def _is_heading_line(self, text: str) -> bool:
        """Whether the end of a block is a heading, for which a terminator is optional."""
        text = self._normalize(text)
        return bool(self._heading.fullmatch(text) or self._open_heading.fullmatch(text))

    def _is_abbreviation(self, before: str, after: str) -> bool:
        """Whether the dot that ends `before` belongs to an abbreviation."""
        words = re.split(r"[\s।]+", before)[-self._max_parts :]
        word = self._clean(words[-1])
        if self._is_known(word):
            return True
        if word in self._number_only:
            return re.match(r"\s*\d", after) is not None
        return self._is_spaced_abbreviation(words, after)

    def _is_spaced_abbreviation(self, words: list[str], after: str) -> bool:
        """Whether the last of `words` is part of an abbreviation such as "কি. মি."."""
        following: list[str] = []
        position = 0
        while len(following) < self._max_parts - 1:
            part = re.compile(r"\s+([^\s.।]+\.)").match(after, position)
            if part is None:
                break
            following.append(part[1])
            position = part.end()

        parts = [*words, *following]
        last = len(words) - 1
        return any(
            self._is_known(self._clean("".join(parts[first:end])))
            for first in range(last + 1)
            for end in range(last + 1, len(parts) + 1)
            if end - first > 1
        )

    def _is_known(self, word: str) -> bool:
        # Accept a capitalised "E.g.", but not "art." for "Art.".
        return word in self._abbreviations or word[:1].lower() + word[1:] in self._abbreviations

    def _clean(self, word: str) -> str:
        """Drop opening brackets and attached numbers: "(৫কি.মি." -> "কি.মি."."""
        return self._normalize(re.sub(r"^[\d.,]+", "", word.lstrip(_OPENERS)))


def _alternatives(keywords: Iterable[str]) -> str:
    return "|".join(re.escape(word.removesuffix(".")) for word in keywords)


def _heading_patterns(keywords: Iterable[str]) -> tuple[re.Pattern[str], re.Pattern[str]]:
    """Match text that is nothing but section numbers, with or without a keyword.

    The second pattern matches a keyword heading with no terminator. A bare number without
    one is not a heading, because it may be the answer.
    """
    keyword = (
        rf"(?:{_alternatives(keywords)})\.?(?:[\s\-–]*(?:{_NUMBER}|{_PARENS})|[\s\-–]+{_LETTER})"
    )
    # One bracket at a time: repeating here and below would backtrack exponentially.
    bare = rf"\(\w{{1,4}}\)(?:{_END})?|{_NUMBER}{_END}"
    complete = rf"(?:(?:{keyword}{_END}|{bare})\s*)"
    return (
        re.compile(f"{complete}+", re.IGNORECASE),
        re.compile(f"{complete}*{keyword}", re.IGNORECASE),
    )
