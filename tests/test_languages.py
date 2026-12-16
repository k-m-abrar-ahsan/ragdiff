from pathlib import Path
from typing import Any

import pytest

from ragdiff.config import Config
from ragdiff.lang.refusals import AnswerKind
from ragdiff.lang.wordlists import LanguageFileError
from ragdiff.languages import Languages

BANGLA_REFUSAL = "উল্লেখ নেই।"


def languages(**settings: Any) -> Languages:
    target = {"type": "http", "url": "http://rag.test"}
    return Languages(
        Config.model_validate({"dataset": "d.jsonl", "target": target, "languages": settings})
    )


def words(folder: Path, text: str) -> dict[str, Any]:
    path = folder / "words.txt"
    path.write_text(text, encoding="utf-8")
    return {"extra": str(path)}


def test_defaults_work_for_every_language() -> None:
    built = languages()
    for lang in ("bn", "bn-latn", "BN-BD", "en", "fr"):
        assert built.classifier(lang).classify("It is not mentioned.") is AnswerKind.REFUSED


def test_extra_refusal_patterns_apply_to_regions_but_not_other_languages(tmp_path: Path) -> None:
    built = languages(bn={"refusal_patterns": words(tmp_path, "জাদুকরী বাক্য")})
    answer = "এটি একটি জাদুকরী বাক্য।"
    assert built.classifier("bn-BD").classify(answer) is AnswerKind.REFUSED
    assert built.classifier("en").classify(answer) is AnswerKind.ANSWERED


def test_bn_settings_leave_banglish_defaults_alone() -> None:
    built = languages(bn={"refusal_patterns": {"also_match": []}})
    assert built.classifier("bn-latn").classify(BANGLA_REFUSAL) is AnswerKind.REFUSED


def test_abbreviations_and_normalizer_steps_are_used(tmp_path: Path) -> None:
    built = languages(
        bn={"normalize": ["nfc"], "abbreviations": words(tmp_path, "জনা.")},
        en={"abbreviations": {"builtin": False}},
    )
    assert built.registry.get("bn").normalize("৫") == "৫"
    assert len(built.registry.get("bn").split_sentences("জনা. করিম এলেন।")) == 1
    assert len(built.registry.get("en").split_sentences("Dr. Karim came.")) == 2


def test_missing_file_is_an_error() -> None:
    with pytest.raises(LanguageFileError, match="nope"):
        languages(bn={"abbreviations": {"extra": "nope.txt"}})
