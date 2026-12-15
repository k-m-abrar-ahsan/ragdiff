"""Classify answers as refused, answered or partial (PRD §8.3, D8, D29, D40-D43)."""

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from ragdiff.lang.base import Language
from ragdiff.lang.bn import compile_pattern, normalize_bangla
from ragdiff.lang.registry import LanguageRegistry
from ragdiff.lang.wordlists import LanguageFileError, parse_lines, read_user_text


class AnswerKind(StrEnum):
    """What an answer does with the question."""

    REFUSED = "refused"
    ANSWERED = "answered"
    PARTIAL = "partial"


@dataclass(frozen=True)
class PatternSource:
    """Where patterns come from: the built-in ones, a user's file, or both."""

    builtin: bool = True
    extra: Path | None = None


class RefusalClassifier:
    """Classifies an answer sentence by sentence, ignoring polite boilerplate."""

    def __init__(
        self,
        registry: LanguageRegistry,
        lang: str,
        refusals: Iterable[re.Pattern[str]],
        boilerplate: Iterable[re.Pattern[str]],
    ) -> None:
        self._registry = registry
        self._lang = lang
        self._refusals = list(refusals)
        self._boilerplate = list(boilerplate)

    @classmethod
    def build(
        cls,
        registry: LanguageRegistry,
        lang: str,
        *,
        also_match: Iterable[str] | None = None,
        refusals: PatternSource | None = None,
        boilerplate: PatternSource | None = None,
    ) -> "RefusalClassifier":
        """Collect the patterns for a case language.

        `also_match` names more languages whose built-in patterns apply; None means the
        default, which is English, plus Bangla for Banglish.
        """
        others = _default_also_match(lang) if also_match is None else also_match
        languages = [registry.get(code) for code in (lang, *others)]
        return cls(
            registry,
            lang,
            _collect(refusals or PatternSource(), languages, lambda x: x.refusal_patterns()),
            _collect(boilerplate or PatternSource(), languages, lambda x: x.boilerplate_patterns()),
        )

    def classify(self, answer: str) -> AnswerKind:
        """Return REFUSED if every sentence refuses, ANSWERED if none does, else PARTIAL.

        Sentences that are only boilerplate don't count.
        """
        language = self._registry.for_text(answer, self._lang)
        refused = answered = False
        for sentence in language.split_sentences(answer):
            text = self._strip_boilerplate(sentence)
            if not any(char.isalnum() for char in text):
                continue
            if any(pattern.search(text) for pattern in self._refusals):
                refused = True
            else:
                answered = True
        if refused:
            return AnswerKind.PARTIAL if answered else AnswerKind.REFUSED
        return AnswerKind.ANSWERED

    def _strip_boilerplate(self, sentence: str) -> str:
        # The Bangla normalizer leaves other scripts readable, and using it for every
        # language keeps the text in the form `compile_pattern` gives the patterns.
        text = normalize_bangla(sentence)
        for pattern in self._boilerplate:
            text = pattern.sub("", text).strip()
        return text


def _default_also_match(lang: str) -> list[str]:
    is_banglish = f"{lang.lower()}-".startswith("bn-latn-")
    return ["bn", "en"] if is_banglish else ["en"]


def _collect(
    source: PatternSource,
    languages: Iterable[Language],
    builtin: Callable[[Language], list[re.Pattern[str]]],
) -> list[re.Pattern[str]]:
    patterns: list[re.Pattern[str]] = []
    if source.builtin:
        for language in languages:
            patterns += builtin(language)
    if source.extra is not None:
        patterns += _read_user_patterns(source.extra)
    return patterns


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
