"""Fallback for languages without their own implementation."""

import re
import unicodedata

# A sentence ends at a run of terminators, plus any closing quotes or brackets,
# followed by whitespace or the end of the text. So "3.5" and "example.com" stay whole.
_SENTENCE = re.compile(r"""\S.*?(?:[.?!]+["'”’)\]]*(?=\s|$)|$)""", re.DOTALL)


class GenericLanguage:
    """NFC, whitespace cleanup and `.?!` sentence splitting."""

    def normalize(self, text: str) -> str:
        """Apply Unicode NFC, collapse whitespace and strip."""
        return " ".join(unicodedata.normalize("NFC", text).split())

    def split_sentences(self, text: str) -> list[str]:
        """Split on `.`, `?` and `!` where they end a word."""
        return _SENTENCE.findall(text.rstrip())
