"""The interface every language implementation provides (PRD §9)."""

from typing import Protocol


class Language(Protocol):
    """Language-specific text handling."""

    def normalize(self, text: str) -> str:
        """Return `text` in a canonical form for matching. Never display the result."""
        ...

    def split_sentences(self, text: str) -> list[str]:
        """Split original (not normalized) text into sentences."""
        ...
