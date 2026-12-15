"""Classify answers as refused, answered or partial (PRD §8.3, D8, D29, D40-D43, D49, D51-D54)."""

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
        leadins: Iterable[re.Pattern[str]],
        negations: Iterable[re.Pattern[str]],
        topics: Iterable[re.Pattern[str]],
        clause_words: Iterable[str],
    ) -> None:
        self._registry = registry
        self._lang = lang
        self._refusals = list(refusals)
        self._boilerplate = list(boilerplate)
        self._leadins = list(leadins)
        self._negations = list(negations)
        self._topics = list(topics)
        words = list(clause_words)
        self._clause_break = _clause_pattern(words)
        self._leading = _clause_pattern(word for word in words if word.endswith(" ,"))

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
        refusals = refusals or PatternSource()
        boilerplate = boilerplate or PatternSource()
        fallback = PatternSource(builtin=refusals.builtin)
        leadins = PatternSource(builtin=boilerplate.builtin)
        return cls(
            registry,
            lang,
            _collect(refusals, languages, lambda x: x.refusal_patterns()),
            _collect(boilerplate, languages, lambda x: x.boilerplate_patterns()),
            _collect(leadins, languages, lambda x: x.leadin_patterns()),
            _collect(fallback, languages, lambda x: x.negation_patterns()),
            _collect(fallback, languages, lambda x: x.topic_patterns()),
            [word for language in languages for word in language.clause_words()],
        )

    def classify(self, answer: str) -> AnswerKind:
        """Return REFUSED if every clause refuses, ANSWERED if none does, else PARTIAL.

        Sentences are split into clauses at words such as "but". Boilerplate and lead-ins
        such as "I searched the documents" don't count, but an answer with nothing
        else besides boilerplate is a refusal.
        """
        language = self._registry.for_text(answer, self._lang)
        refused = unclear = answered = boilerplate = False
        for sentence in language.split_sentences(answer):
            text, stripped = self._strip_boilerplate(sentence)
            boilerplate = boilerplate or stripped
            for clause in self._clauses(text):
                if not any(char.isalnum() for char in clause):
                    continue
                if any(pattern.search(clause) for pattern in self._refusals):
                    refused = True
                elif self._may_be_refusal(clause):
                    unclear = True
                elif not any(p.fullmatch(clause.strip(" .,;:-")) for p in self._leadins):
                    answered = True
        if refused and not answered:
            return AnswerKind.REFUSED
        if refused or unclear:
            return AnswerKind.PARTIAL
        if boilerplate and not answered:
            return AnswerKind.REFUSED  # "Sorry, please contact the office."
        return AnswerKind.ANSWERED

    def _may_be_refusal(self, clause: str) -> bool:
        """Whether a clause negates something about the source material (D54).

        Broad on purpose: reading a refusal as an answer is the worst mistake. But "You need
        no documents" matches too, so on its own this only makes an answer partial.
        """
        return any(p.search(clause) for p in self._negations) and any(
            p.search(clause) for p in self._topics
        )

    def _clauses(self, text: str) -> list[str]:
        text = text.lstrip(" -•*")
        if self._leading.match(text):
            # "Although the fee is 3 taka, ...". The space keeps "3,000" whole.
            first, _, rest = text.partition(", ")
            return [*self._clause_break.split(first), *self._clause_break.split(rest)]
        return self._clause_break.split(text)

    def _strip_boilerplate(self, sentence: str) -> tuple[str, bool]:
        """Return the normalized sentence without boilerplate, and whether it had any."""
        # The Bangla normalizer leaves other scripts readable, and using it for every
        # language keeps the text in the form `compile_pattern` gives the patterns.
        text = normalize_bangla(sentence)
        found = False
        for pattern in self._boilerplate:
            text, count = pattern.subn("", text)
            text = text.strip()
            found = found or count > 0
        return text, found


def _default_also_match(lang: str) -> list[str]:
    is_banglish = f"{lang.lower()}-".startswith("bn-latn-")
    return ["bn", "en"] if is_banglish else ["en"]


def _clause_pattern(words: Iterable[str]) -> re.Pattern[str]:
    """Match any of `words` as a whole word, or anywhere if it is punctuation."""
    parts = []
    for word in words:
        word = word.removesuffix(" ,")
        escaped = re.escape(normalize_bangla(word))
        # Not \b, which also matches inside Bangla words, next to vowel signs.
        whole = rf"(?<![^\s,.;:()–—-]){escaped}(?![^\s,.;:()–—-])"
        parts.append(whole if any(char.isalnum() for char in word) else escaped)
    # With no words, match nothing rather than everywhere.
    return re.compile("|".join(parts) or r"(?!)", re.IGNORECASE)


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
