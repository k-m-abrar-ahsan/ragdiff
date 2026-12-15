"""Synthetic tests for the Bangla normalizer.

Real strings from the owner will be added from tests/fixtures/bn_real.txt (see PRD §19).
Invisible and look-alike characters are written as escapes so the inputs are unambiguous.
"""

from itertools import combinations, product

import pytest

from ragdiff.lang.bn import NormalizeStep, normalize_bangla

ZWNJ, ZWJ = "\u200c", "\u200d"
NUKTA = "\u09bc"
RRA, RHA, YYA = "\u09dc", "\u09dd", "\u09df"  # precomposed
RRA_D, RHA_D, YYA_D = "ড" + NUKTA, "ঢ" + NUKTA, "য" + NUKTA  # decomposed

LETTERS = [
    pytest.param(RRA, RRA_D, id="rra"),
    pytest.param(RHA, RHA_D, id="rha"),
    pytest.param(YYA, YYA_D, id="yya"),
]
JOINERS = [
    pytest.param("", id="no-joiner"),
    pytest.param(ZWNJ, id="zwnj"),
    pytest.param(ZWJ, id="zwj"),
]


INVISIBLE = [
    pytest.param("\u200b", id="zero-width-space"),
    pytest.param("\u00ad", id="soft-hyphen"),
    pytest.param("\u2060", id="word-joiner"),
    pytest.param("\ufeff", id="mid-text-bom"),
]


# Each step alone


@pytest.mark.parametrize(
    ("step", "text", "expected"),
    [
        pytest.param("zero_width", f"র{ZWJ}্যাব ক{ZWNJ}খ", "র্যাব কখ", id="zero_width"),
        pytest.param("nfc", "কো", "কো", id="nfc-o-sign"),
        pytest.param("nfc", "কৌ", "কৌ", id="nfc-au-sign"),
        pytest.param("nfc", RRA, RRA_D, id="nfc-decomposes-nukta-letters"),
        pytest.param("nukta", RRA_D + RHA_D + YYA_D, RRA + RHA + YYA, id="nukta"),
        pytest.param("nukta", RRA + RHA + YYA, RRA + RHA + YYA, id="nukta-keeps-precomposed"),
        pytest.param("nukta", "ক" + NUKTA, "ক" + NUKTA, id="nukta-ignores-other-letters"),
        pytest.param("digits", "০১২৩৪৫৬৭৮৯", "0123456789", id="digits"),
        pytest.param("digits", "ধারা 66", "ধারা 66", id="digits-keeps-ascii"),
        pytest.param("danda", "শেষ।", "শেষ.", id="danda"),
        pytest.param("whitespace", " ক \n\t খ\u00a0গ ", "ক খ গ", id="whitespace"),
    ],
)
def test_single_step(step: str, text: str, expected: str) -> None:
    assert normalize_bangla(text, [step]) == expected


@pytest.mark.parametrize("char", INVISIBLE)
def test_zero_width_step_removes_invisible_characters(char: str) -> None:
    assert normalize_bangla(f"{char}ক{char}খ{char}", ["zero_width"]) == "কখ"


def test_whitespace_step_maps_nbsp_to_a_space() -> None:
    assert normalize_bangla("৫০\u00a0টাকা", ["whitespace"]) == "৫০ টাকা"


# Toggling


@pytest.mark.parametrize(
    ("step", "text"),
    [
        ("zero_width", f"ক{ZWNJ}খ"),
        ("nfc", "কো"),
        ("nukta", RRA_D),
        ("digits", "৬৬"),
        ("danda", "শেষ।"),
        ("whitespace", "ক  খ"),
    ],
)
def test_disabled_step_leaves_its_characters_alone(step: str, text: str) -> None:
    others = [s for s in NormalizeStep if s != step]
    assert normalize_bangla(text, others) == text
    assert normalize_bangla(text) != text


def test_no_steps_returns_text_unchanged() -> None:
    text = f" {RRA_D}{ZWJ} ৬৬। "
    assert normalize_bangla(text, []) == text


def test_step_order_in_config_has_no_effect() -> None:
    text = f" ড{ZWNJ}{NUKTA}  ৬৬। "
    assert normalize_bangla(text, reversed(NormalizeStep)) == normalize_bangla(text) == f"{RRA} 66."


def test_unknown_step_is_rejected() -> None:
    with pytest.raises(ValueError, match="nukat"):
        normalize_bangla("ক", ["nukat"])


# All steps together


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("", "", id="empty"),
        pytest.param(" \n ", "", id="only-whitespace"),
        pytest.param(ZWNJ + ZWJ, "", id="only-joiners"),
        pytest.param("ধারা ৬৬।", "ধারা 66.", id="section-number"),
        pytest.param("৫,০০০ টাকা", "5,000 টাকা", id="amount"),
        pytest.param("৩.৫ কিমি", "3.5 কিমি", id="decimal"),
        pytest.param("Section ৬৬ অনুযায\u09bcী", f"Section 66 অনুযা{YYA}ী", id="mixed-scripts"),
        pytest.param("Jonaki  Library, 4 boi", "Jonaki Library, 4 boi", id="latin-text"),
        pytest.param("কী? না!", "কী? না!", id="other-punctuation-kept"),
    ],
)
def test_all_steps(text: str, expected: str) -> None:
    assert normalize_bangla(text) == expected


def test_same_word_typed_differently_matches() -> None:
    variants = [
        f"গা{RRA}ি",
        f"গা{RRA_D}ি",
        f"গা{RRA}{ZWJ}ি",
        f"গাড{ZWNJ}{NUKTA}ি",
    ]
    assert {normalize_bangla(v) for v in variants} == {f"গা{RRA}ি"}


# Idempotence (D6)


@pytest.mark.parametrize("joiner", JOINERS + INVISIBLE)
@pytest.mark.parametrize(("precomposed", "decomposed"), LETTERS)
def test_precomposed_input_is_stable(precomposed: str, decomposed: str, joiner: str) -> None:
    once = normalize_bangla(f"ক{precomposed}{joiner}া")
    assert once == f"ক{precomposed}া"
    assert normalize_bangla(once) == once


@pytest.mark.parametrize("joiner", JOINERS + INVISIBLE)
@pytest.mark.parametrize(("precomposed", "decomposed"), LETTERS)
def test_decomposed_input_is_stable(precomposed: str, decomposed: str, joiner: str) -> None:
    base, nukta = decomposed
    once = normalize_bangla(f"ক{base}{joiner}{nukta}া")
    assert once == f"ক{precomposed}া"
    assert normalize_bangla(once) == once


@pytest.mark.parametrize("joiner", JOINERS + INVISIBLE)
def test_split_vowel_sign_is_stable(joiner: str) -> None:
    once = normalize_bangla(f"কে{joiner}া")
    assert once == "কো"
    assert normalize_bangla(once) == once


ALPHABET = ["ড", RRA, NUKTA, "্", "ে", "া", ZWNJ, ZWJ, "\u200b", "\u00ad", "\u00a0", "০", "।", " "]


def test_idempotent_for_every_short_combination() -> None:
    for chars in product(ALPHABET, repeat=4):
        once = normalize_bangla("".join(chars))
        assert normalize_bangla(once) == once, ascii("".join(chars))


def test_idempotent_for_every_set_of_steps() -> None:
    texts = ["".join(chars) for chars in product(ALPHABET, repeat=3)]
    for size in range(len(NormalizeStep) + 1):
        for steps in combinations(NormalizeStep, size):
            for text in texts:
                once = normalize_bangla(text, steps)
                assert normalize_bangla(once, steps) == once, (steps, ascii(text))
