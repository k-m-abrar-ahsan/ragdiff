"""Fallback for languages without their own implementation."""

import unicodedata
from collections.abc import Iterable

from ragdiff.lang.sentences import LATIN_BOUNDARY, SentenceSplitter, load_builtin_words


class GenericLanguage:
    """NFC, whitespace cleanup and `.?!` sentence splitting with English abbreviations."""

    def __init__(self, extra_abbreviations: Iterable[str] = ()) -> None:
        self._splitter = SentenceSplitter(
            LATIN_BOUNDARY,
            abbreviations=[*load_builtin_words("abbreviations", "en"), *extra_abbreviations],
            headings=load_builtin_words("headings", "en"),
            normalize=self.normalize,
        )

    def normalize(self, text: str) -> str:
        """Apply Unicode NFC, collapse whitespace and strip."""
        return " ".join(unicodedata.normalize("NFC", text).split())

    def split_sentences(self, text: str) -> list[str]:
        """Split on `.`, `?` and `!` where they end a word."""
        return self._splitter.split(text)
