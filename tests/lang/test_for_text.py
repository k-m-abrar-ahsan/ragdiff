import pytest

from ragdiff.lang.generic import GenericLanguage
from ragdiff.lang.registry import LanguageRegistry

BN, EN = GenericLanguage(), GenericLanguage()


@pytest.mark.parametrize(
    ("text", "code", "expected"),
    [
        ("plain text", "en", EN),
        ("ধারা ৬৬", "en", BN),
        ("Section ৬৬", "en", BN),
        ("ধারা", "bn", BN),
        ("plain text", "bn", BN),
    ],
)
def test_bangla_script_wins_over_the_case_language(
    text: str, code: str, expected: GenericLanguage
) -> None:
    assert LanguageRegistry({"bn": BN, "en": EN}).for_text(text, code) is expected
