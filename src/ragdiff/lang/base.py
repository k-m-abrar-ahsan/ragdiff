"""The interface every language implementation provides (PRD §9)."""

import re
from typing import Protocol


class Language(Protocol):
    """Language-specific text handling."""

    def normalize(self, text: str) -> str:
        """Return `text` in a canonical form for matching. Never display the result."""
        ...

    def split_sentences(self, text: str) -> list[str]:
        """Split original (not normalized) text into sentences."""
        ...

    def refusal_patterns(self) -> list[re.Pattern[str]]:
        """Return the built-in patterns that mark a sentence as a refusal."""
        ...

    def boilerplate_patterns(self) -> list[re.Pattern[str]]:
        """Return the built-in patterns for openers and closers that carry no answer."""
        ...

    def leadin_patterns(self) -> list[re.Pattern[str]]:
        """Return the built-in patterns for clauses that only say where the model looked."""
        ...

    def negation_patterns(self) -> list[re.Pattern[str]]:
        """Return the built-in negations for the broad refusal fallback."""
        ...

    def topic_patterns(self) -> list[re.Pattern[str]]:
        """Return the built-in words for the source material, for the same fallback."""
        ...

    def clause_words(self) -> list[str]:
        """Return the words and signs that join two clauses, such as "but".

        A trailing " ," marks a word that, at the start, also splits at the first comma.
        """
        ...
