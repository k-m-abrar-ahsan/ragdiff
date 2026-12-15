"""Detect answers that decline to answer (PRD §8.3, D8, D29)."""

import re
from collections.abc import Iterable
from pathlib import Path

from ragdiff.lang.bn import compile_pattern, normalize_bangla
from ragdiff.lang.registry import LanguageRegistry
from ragdiff.lang.wordlists import LanguageFileError, parse_lines, read_user_text


class RefusalMatcher:
    """Matches answers against refusal patterns, built-in and user-supplied."""

    def __init__(self, patterns: Iterable[re.Pattern[str]]) -> None:
        self._patterns = list(patterns)

    @classmethod
    def build(
        cls,
        registry: LanguageRegistry,
        lang: str,
        *,
        also_match: Iterable[str] | None = None,
        builtin: bool = True,
        extra: Path | None = None,
    ) -> "RefusalMatcher":
        """Collect the patterns for a case language.

        `also_match` names more languages whose built-in patterns apply; None means the
        default, which is English, plus Bangla for Banglish. `builtin=False` uses only
        the patterns in the `extra` file.
        """
        patterns: list[re.Pattern[str]] = []
        if builtin:
            others = _default_also_match(lang) if also_match is None else also_match
            for code in (lang, *others):
                patterns += registry.get(code).refusal_patterns()
        if extra is not None:
            patterns += _read_user_patterns(extra)
        return cls(patterns)

    def matches(self, answer: str) -> bool:
        """Whether any pattern occurs in the answer."""
        # The Bangla normalizer leaves other scripts readable, and using it for every
        # language keeps the text in the form `compile_pattern` gives the patterns.
        text = normalize_bangla(answer)
        return any(pattern.search(text) for pattern in self._patterns)


def _default_also_match(lang: str) -> list[str]:
    is_banglish = f"{lang.lower()}-".startswith("bn-latn-")
    return ["bn", "en"] if is_banglish else ["en"]


def _read_user_patterns(path: Path) -> list[re.Pattern[str]]:
    patterns = []
    for number, line in parse_lines(read_user_text(path)):
        try:
            patterns.append(compile_pattern(line))
        except re.error as error:
            raise LanguageFileError(
                f"{path}:{number}: invalid pattern '{line}': {error}"
            ) from error
    return patterns
