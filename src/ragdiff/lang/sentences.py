"""Sentence splitting shared by the language implementations (PRD D9, D33-D37)."""

import re
from collections.abc import Callable, Iterable
from importlib.resources import files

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

# Abbreviations that are also ordinary words, and so only count before a number.
_NUMBER_ONLY = {"no."}


def load_builtin_words(kind: str, name: str) -> list[str]:
    """Read a built-in word list, such as `abbreviations/bn.txt` or `headings/en.txt`."""
    resource = files("ragdiff.lang") / kind / f"{name}.txt"
    return parse_words(resource.read_text(encoding="utf-8"))


def parse_words(text: str) -> list[str]:
    """Return one entry per line, skipping blank lines and # comments."""
    lines = (line.strip() for line in text.splitlines())
    return [line for line in lines if line and not line.startswith("#")]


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
        self._heading = _heading_pattern(keywords)

    def split(self, text: str) -> list[str]:
        """Return the sentences of `text`, unchanged apart from surrounding whitespace."""
        sentences = []
        start = 0
        for match in self._boundary.finditer(text):
            is_single_dot = match[0].rstrip(_CLOSERS) == "."
            if is_single_dot and self._is_abbreviation(
                text[start : match.start() + 1], text[match.end() :]
            ):
                continue
            sentence = text[start : match.end()].strip()
            if self._heading.fullmatch(self._normalize(sentence)):
                continue  # keep `start`, so the heading joins the next sentence
            sentences.append(sentence)
            start = match.end()
        rest = text[start:].strip()
        return [*sentences, rest] if rest else sentences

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


def _heading_pattern(keywords: Iterable[str]) -> re.Pattern[str]:
    """Match text that is nothing but section numbers, with or without a keyword."""
    words = "|".join(re.escape(word.removesuffix(".")) for word in keywords)
    numbered = rf"(?:{words})\.?(?:[\s\-–]*(?:{_NUMBER}|{_PARENS})|[\s\-–]+{_LETTER}){_END}"
    # One bracket at a time: repeating here and below would backtrack exponentially.
    bare = rf"\(\w{{1,4}}\)(?:{_END})?|{_NUMBER}{_END}"
    return re.compile(rf"(?:(?:{numbered}|{bare})\s*)+", re.IGNORECASE)
