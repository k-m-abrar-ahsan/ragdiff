"""Sentence splitting shared by the language implementations (PRD D9, D33-D35)."""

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

# One or more bare section or clause numbers: "66.", "৬৬ক।", "3.1.", "(ক)", "৬৬। (১)"
_MARKERS = re.compile(r"(?:(?:\(\w{1,4}\)[.।]?|\d{1,4}(?:\.\d{1,3})*\w?[.।])\s*)+")

# Abbreviations that are also ordinary words, and so only count before a number.
_NUMBER_ONLY = {"no."}


def load_abbreviations(name: str) -> list[str]:
    """Read a built-in list from `abbreviations/<name>.txt`, skipping blanks and # comments."""
    text = (files("ragdiff.lang") / "abbreviations" / f"{name}.txt").read_text(encoding="utf-8")
    lines = (line.strip() for line in text.splitlines())
    return [line for line in lines if line and not line.startswith("#")]


class SentenceSplitter:
    """Splits text at a boundary pattern, except after abbreviations and bare section numbers."""

    def __init__(
        self,
        boundary: re.Pattern[str],
        abbreviations: Iterable[str],
        normalize: Callable[[str], str],
    ) -> None:
        self._boundary = boundary
        self._normalize = normalize
        self._abbreviations = {normalize(item) for item in abbreviations}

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
            if _MARKERS.fullmatch(sentence):
                continue  # keep `start`, so the number joins the next sentence
            sentences.append(sentence)
            start = match.end()
        rest = text[start:].strip()
        return [*sentences, rest] if rest else sentences

    def _is_abbreviation(self, before: str, after: str) -> bool:
        """Whether `before`, which ends in a dot, ends in an abbreviation."""
        word = re.split(r"[\s।]", before)[-1].lstrip(_OPENERS)
        word = self._normalize(re.sub(r"^[\d.,]+", "", word))  # "৫কি.মি." -> "কি.মি."
        if word.lower() in _NUMBER_ONLY:
            return re.match(r"\s*\d", after) is not None
        # Accept a capitalised "E.g.", but not "art." for "Art.".
        return word in self._abbreviations or word[:1].lower() + word[1:] in self._abbreviations
