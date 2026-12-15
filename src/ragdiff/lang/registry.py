"""Look up the implementation for a language code."""

import re
from collections.abc import Mapping

from ragdiff.lang.base import Language
from ragdiff.lang.bn import BanglaLanguage
from ragdiff.lang.generic import GenericLanguage

_BANGLA_SCRIPT = re.compile("[\u0980-\u09ff]")


class LanguageRegistry:
    """Maps language codes to implementations, with a fallback for unknown ones."""

    def __init__(self, languages: Mapping[str, Language], fallback: Language | None = None) -> None:
        self._languages = {code.lower(): language for code, language in languages.items()}
        self._fallback = fallback or GenericLanguage()

    def get(self, code: str) -> Language:
        """Return the most specific match: `bn-latn-x`, then `bn-latn`, then `bn`, then fallback.

        Codes are case-insensitive.
        """
        parts = code.lower().split("-")
        while parts:
            language = self._languages.get("-".join(parts))
            if language is not None:
                return language
            parts.pop()
        return self._fallback

    def for_text(self, text: str, code: str) -> Language:
        """Return Bangla if `text` contains Bangla script, else the language for `code`.

        An English or Banglish case can still get a Bangla answer or cite a Bangla chunk (D7).
        """
        return self.get("bn" if _BANGLA_SCRIPT.search(text) else code)


def default_registry() -> LanguageRegistry:
    """Return a registry with the built-in languages."""
    return LanguageRegistry({"bn": BanglaLanguage(), "bn-latn": BanglaLanguage(patterns="bn-latn")})
