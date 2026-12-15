"""Bangla text normalization and sentence splitting (PRD §9.1, D4-D6, D32)."""

import re
import unicodedata
from collections.abc import Callable, Iterable
from enum import StrEnum

from ragdiff.lang.sentences import DANDA_BOUNDARY, SentenceSplitter
from ragdiff.lang.wordlists import load_builtin_words


class NormalizeStep(StrEnum):
    """Normalizer steps, in the order they always run.

    Invisible characters go first: one sitting inside a composable sequence would
    otherwise block composition on the first pass but not the second. Nukta must follow NFC, because
    NFC decomposes U+09DC, U+09DD and U+09DF.
    """

    ZERO_WIDTH = "zero_width"
    NFC = "nfc"
    NUKTA = "nukta"
    DIGITS = "digits"
    DANDA = "danda"
    WHITESPACE = "whitespace"


# ZWNJ, ZWJ, zero-width space, soft hyphen, word joiner, BOM
_INVISIBLE = str.maketrans("", "", "\u200c\u200d\u200b\u00ad\u2060\ufeff")
_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")


def _compose_nukta(text: str) -> str:
    return (
        text.replace("\u09a1\u09bc", "\u09dc")
        .replace("\u09a2\u09bc", "\u09dd")
        .replace("\u09af\u09bc", "\u09df")
    )


_STEPS: dict[NormalizeStep, Callable[[str], str]] = {
    NormalizeStep.ZERO_WIDTH: lambda text: text.translate(_INVISIBLE),
    NormalizeStep.NFC: lambda text: unicodedata.normalize("NFC", text),
    NormalizeStep.NUKTA: _compose_nukta,
    NormalizeStep.DIGITS: lambda text: text.translate(_DIGITS),
    NormalizeStep.DANDA: lambda text: text.replace("\u0964", "."),
    NormalizeStep.WHITESPACE: lambda text: " ".join(text.split()),  # includes NBSP
}


def normalize_bangla(text: str, steps: Iterable[str] = tuple(NormalizeStep)) -> str:
    """Return `text` in a canonical form for matching. Never display the result.

    `steps` selects which steps run; their order is fixed. Raises `ValueError` for
    an unknown step name.
    """
    enabled = {NormalizeStep(step) for step in steps}
    for step in NormalizeStep:
        if step in enabled:
            text = _STEPS[step](text)
    return text


def compile_pattern(pattern: str) -> re.Pattern[str]:
    """Compile a regex to match text that went through `normalize_bangla`.

    Letters get the same treatment as the text, but not the other steps: turning a danda
    into "." would make it a wildcard (D8).
    """
    letter_steps = [NormalizeStep.ZERO_WIDTH, NormalizeStep.NFC, NormalizeStep.NUKTA]
    return re.compile(normalize_bangla(pattern, letter_steps), re.IGNORECASE)


class BanglaLanguage:
    """Bangla and Banglish text handling."""

    def __init__(
        self,
        steps: Iterable[str] = tuple(NormalizeStep),
        *,
        builtin_abbreviations: bool = True,
        extra_abbreviations: Iterable[str] = (),
        patterns: str = "bn",
    ) -> None:
        self._steps = tuple(steps)
        self._refusal_patterns = [
            compile_pattern(line) for line in load_builtin_words("patterns", patterns)
        ]
        self._boilerplate_patterns = [
            compile_pattern(line) for line in load_builtin_words("boilerplate", patterns)
        ]
        self._leadin_patterns = [
            compile_pattern(line) for line in load_builtin_words("leadins", patterns)
        ]
        self._negation_patterns = [
            compile_pattern(line) for line in load_builtin_words("negations", patterns)
        ]
        self._topic_patterns = [
            compile_pattern(line) for line in load_builtin_words("topics", patterns)
        ]
        self._clause_words = load_builtin_words("clauses", patterns)
        # Bangla legal text mixes in English, so both lists apply.
        builtin = (
            load_builtin_words("abbreviations", "bn") + load_builtin_words("abbreviations", "en")
            if builtin_abbreviations
            else []
        )
        self._splitter = SentenceSplitter(
            DANDA_BOUNDARY,
            abbreviations=[*builtin, *extra_abbreviations],
            headings=[
                *load_builtin_words("headings", "bn"),
                *load_builtin_words("headings", "en"),
            ],
            normalize=normalize_bangla,
        )

    def normalize(self, text: str) -> str:
        """Run the enabled normalizer steps."""
        return normalize_bangla(text, self._steps)

    def split_sentences(self, text: str) -> list[str]:
        """Split on `।`, `?`, `!` and `.`."""
        return self._splitter.split(text)

    def refusal_patterns(self) -> list[re.Pattern[str]]:
        """Return the built-in Bangla or Banglish refusal patterns."""
        return self._refusal_patterns

    def boilerplate_patterns(self) -> list[re.Pattern[str]]:
        """Return the built-in Bangla or Banglish openers and closers."""
        return self._boilerplate_patterns

    def leadin_patterns(self) -> list[re.Pattern[str]]:
        """Return the built-in Bangla or Banglish lead-ins."""
        return self._leadin_patterns

    def negation_patterns(self) -> list[re.Pattern[str]]:
        """Return the built-in Bangla or Banglish negations."""
        return self._negation_patterns

    def topic_patterns(self) -> list[re.Pattern[str]]:
        """Return the built-in Bangla or Banglish words for the source material."""
        return self._topic_patterns

    def clause_words(self) -> list[str]:
        """Return the built-in Bangla or Banglish clause words."""
        return self._clause_words
