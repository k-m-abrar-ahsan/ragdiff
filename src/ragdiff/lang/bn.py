"""Bangla text normalization (PRD §9.1, D4-D6)."""

import unicodedata
from collections.abc import Callable, Iterable
from enum import StrEnum


class NormalizeStep(StrEnum):
    """Normalizer steps, in the order they always run.

    Joiners go first: one sitting inside a composable sequence would otherwise block
    composition on the first pass but not the second. Nukta must follow NFC, because
    NFC decomposes U+09DC, U+09DD and U+09DF.
    """

    ZERO_WIDTH = "zero_width"
    NFC = "nfc"
    NUKTA = "nukta"
    DIGITS = "digits"
    DANDA = "danda"
    WHITESPACE = "whitespace"


_JOINERS = str.maketrans("", "", "‌‍")
_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")


def _compose_nukta(text: str) -> str:
    return text.replace("ড়", "ড়").replace("ঢ়", "ঢ়").replace("য়", "য়")


_STEPS: dict[NormalizeStep, Callable[[str], str]] = {
    NormalizeStep.ZERO_WIDTH: lambda text: text.translate(_JOINERS),
    NormalizeStep.NFC: lambda text: unicodedata.normalize("NFC", text),
    NormalizeStep.NUKTA: _compose_nukta,
    NormalizeStep.DIGITS: lambda text: text.translate(_DIGITS),
    NormalizeStep.DANDA: lambda text: text.replace("।", "."),
    NormalizeStep.WHITESPACE: lambda text: " ".join(text.split()),
}


def normalize_bangla(text: str, steps: Iterable[str] = tuple(NormalizeStep)) -> str:
    """Return `text` in a canonical form for matching. Never display the result.

    `steps` selects which steps run; their order is fixed. Raises `ValueError` for
    an unknown step name.
    """
    enabled = {NormalizeStep(step) for step in steps}
    for step in NormalizeStep:
        if step in enabled:
            text = _STEPS[step](text)
    return text
