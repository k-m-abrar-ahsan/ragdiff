import pytest

from ragdiff.lang.generic import GenericLanguage
from ragdiff.lang.registry import LanguageRegistry

BN, BN_LATN, FALLBACK = GenericLanguage(), GenericLanguage(), GenericLanguage()


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("bn", BN),
        ("BN", BN),
        ("bn-BD", BN),
        ("bn-latn", BN_LATN),
        ("bn-Latn-BD", BN_LATN),
        ("sw", FALLBACK),
        ("bnx", FALLBACK),
    ],
)
def test_lookup_picks_the_most_specific_match(code: str, expected: GenericLanguage) -> None:
    registry = LanguageRegistry({"bn": BN, "bn-Latn": BN_LATN}, fallback=FALLBACK)
    assert registry.get(code) is expected


def test_unregistered_variant_uses_base_language() -> None:
    assert LanguageRegistry({"bn": BN}).get("bn-latn") is BN


def test_default_fallback_is_generic() -> None:
    assert isinstance(LanguageRegistry({}).get("sw"), GenericLanguage)
