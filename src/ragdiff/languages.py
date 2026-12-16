"""Build the language layer from the `languages` config section (PRD §6.4, D29, D38, D41)."""

from ragdiff.config import Config, LanguageConfig, ListConfig
from ragdiff.lang.base import Language
from ragdiff.lang.bn import BanglaLanguage
from ragdiff.lang.generic import GenericLanguage
from ragdiff.lang.refusals import PatternSource, RefusalClassifier
from ragdiff.lang.registry import LanguageRegistry
from ragdiff.lang.wordlists import read_user_words

_BUILTIN = ("bn", "bn-latn")


class Languages:
    """The configured languages. Raises `LanguageFileError` if a user's file can't be used."""

    def __init__(self, config: Config) -> None:
        configured = {code.lower(): settings for code, settings in config.languages.items()}
        self._settings = {code: LanguageConfig() for code in _BUILTIN} | configured
        self.registry = LanguageRegistry(
            {code: _build(code, settings) for code, settings in self._settings.items()}
        )
        self._classifiers: dict[str, RefusalClassifier] = {}

    def classifier(self, lang: str) -> RefusalClassifier:
        """Return the refusal classifier for cases in `lang`."""
        lang = lang.lower()
        if lang not in self._classifiers:
            settings = self._settings_for(lang)
            self._classifiers[lang] = RefusalClassifier.build(
                self.registry,
                lang,
                also_match=settings.refusal_patterns.also_match,
                refusals=_source(settings.refusal_patterns),
                boilerplate=_source(settings.boilerplate),
            )
        return self._classifiers[lang]

    def _settings_for(self, lang: str) -> LanguageConfig:
        """Return the most specific settings, with the same rule as `LanguageRegistry.get`.

        So `bn-BD` uses the settings for `bn`, but `bn-latn` has its own.
        """
        parts = lang.split("-")
        while parts:
            settings = self._settings.get("-".join(parts))
            if settings is not None:
                return settings
            parts.pop()
        return LanguageConfig()


def _build(code: str, settings: LanguageConfig) -> Language:
    builtin = settings.abbreviations.builtin
    path = settings.abbreviations.extra
    extra = read_user_words(path) if path else []
    if code.split("-")[0] != "bn":
        return GenericLanguage(builtin_abbreviations=builtin, extra_abbreviations=extra)
    return BanglaLanguage(
        settings.normalize,
        builtin_abbreviations=builtin,
        extra_abbreviations=extra,
        patterns="bn-latn" if code.startswith("bn-latn") else "bn",
    )


def _source(settings: ListConfig) -> PatternSource:
    return PatternSource(builtin=settings.builtin, extra=settings.extra)
