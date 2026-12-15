"""Fallback for languages without their own implementation."""

import re
import unicodedata
from collections.abc import Iterable

from ragdiff.lang.bn import compile_pattern
from ragdiff.lang.sentences import LATIN_BOUNDARY, SentenceSplitter
from ragdiff.lang.wordlists import load_builtin_words


class GenericLanguage:
    """NFC, whitespace cleanup and `.?!` sentence splitting with English abbreviations."""

    def __init__(
        self, *, builtin_abbreviations: bool = True, extra_abbreviations: Iterable[str] = ()
    ) -> None:
        builtin = load_builtin_words("abbreviations", "en") if builtin_abbreviations else []
        self._refusal_patterns = [
            compile_pattern(line) for line in load_builtin_words("patterns", "en")
        ]
        self._boilerplate_patterns = [
            compile_pattern(line) for line in load_builtin_words("boilerplate", "en")
        ]
        self._leadin_patterns = [
            compile_pattern(line) for line in load_builtin_words("leadins", "en")
        ]
        self._negation_patterns = [
            compile_pattern(line) for line in load_builtin_words("negations", "en")
        ]
        self._topic_patterns = [
            compile_pattern(line) for line in load_builtin_words("topics", "en")
        ]
        self._clause_words = load_builtin_words("clauses", "en")
        self._splitter = SentenceSplitter(
            LATIN_BOUNDARY,
            abbreviations=[*builtin, *extra_abbreviations],
            headings=load_builtin_words("headings", "en"),
            normalize=self.normalize,
        )

    def normalize(self, text: str) -> str:
        """Apply Unicode NFC, collapse whitespace and strip."""
        return " ".join(unicodedata.normalize("NFC", text).split())

    def split_sentences(self, text: str) -> list[str]:
        """Split on `.`, `?` and `!` where they end a word."""
        return self._splitter.split(text)

    def refusal_patterns(self) -> list[re.Pattern[str]]:
        """Return the built-in English refusal patterns."""
        return self._refusal_patterns

    def boilerplate_patterns(self) -> list[re.Pattern[str]]:
        """Return the built-in English openers and closers."""
        return self._boilerplate_patterns

    def leadin_patterns(self) -> list[re.Pattern[str]]:
        """Return the built-in English lead-ins."""
        return self._leadin_patterns

    def negation_patterns(self) -> list[re.Pattern[str]]:
        """Return the built-in English negations."""
        return self._negation_patterns

    def topic_patterns(self) -> list[re.Pattern[str]]:
        """Return the built-in English words for the source material."""
        return self._topic_patterns

    def clause_words(self) -> list[str]:
        """Return the built-in English clause words."""
        return self._clause_words
