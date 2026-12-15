import pytest

from ragdiff.lang.bn import BanglaLanguage
from ragdiff.lang.registry import default_registry

bangla = BanglaLanguage()

BN_ABBREVIATIONS = (
    "ডা. মো. মোছা. ড. অধ্যা. মি. কি.মি. সে.মি. মি.মি. কি.গ্রা. লি. খ্রি. খ্রি.পূ. পৃ. বি.দ্র. নং."
).split()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("", [], id="empty"),
        pytest.param(" \n ", [], id="blank"),
        pytest.param("পাঠাগার খোলা", ["পাঠাগার খোলা"], id="no-terminator"),
        pytest.param(
            "পাঠাগার খোলা। কেন? দারুণ! শেষ.",
            ["পাঠাগার খোলা।", "কেন?", "দারুণ!", "শেষ."],
            id="every-terminator",
        ),
        pytest.param("এক আছে।দুই আছে।", ["এক আছে।", "দুই আছে।"], id="danda-without-space"),
        pytest.param("এক আছে ।\nদুই আছে ।", ["এক আছে ।", "দুই আছে ।"], id="space-before-danda"),
        pytest.param("“বই দিন।” তিনি বললেন।", ["“বই দিন।”", "তিনি বললেন।"], id="closing-quote"),
        pytest.param("ফি ৩.৫ টাকা। শেষ।", ["ফি ৩.৫ টাকা।", "শেষ।"], id="bangla-decimal"),
        pytest.param("ফি 3.5 টাকা। শেষ।", ["ফি 3.5 টাকা।", "শেষ।"], id="ascii-decimal"),
    ],
)
def test_terminators(text: str, expected: list[str]) -> None:
    assert bangla.split_sentences(text) == expected


@pytest.mark.parametrize("abbreviation", BN_ABBREVIATIONS)
def test_bangla_abbreviation_does_not_end_a_sentence(abbreviation: str) -> None:
    text = f"এখানে {abbreviation} রহমান আছেন।"
    assert bangla.split_sentences(f"{text} শেষ।") == [text, "শেষ।"]


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("দূরত্ব ৫কি.মি. হবে।", id="number-attached"),
        pytest.param("দূরত্ব ৩.৫কি.মি. হবে।", id="decimal-attached"),
        pytest.param("তিনি (ডা. রহমান) এলেন।", id="after-bracket"),
        pytest.param("Dr. Rahman এবং Sec. 66 দেখুন।", id="english-in-bangla"),
        pytest.param("ধারা No. ৬৬ দেখুন।", id="no-before-bangla-digit"),
    ],
)
def test_abbreviation_in_context(text: str) -> None:
    assert bangla.split_sentences(text) == [text]


def test_word_ending_like_an_abbreviation_still_splits() -> None:
    assert bangla.split_sentences("সে আমি. তুমি কে?") == ["সে আমি.", "তুমি কে?"]


def test_abbreviation_after_unspaced_danda() -> None:
    assert bangla.split_sentences("শেষ।ডা. রহমান এলেন।") == ["শেষ।", "ডা. রহমান এলেন।"]


@pytest.mark.parametrize(
    "marker",
    ["৬৬।", "৬৬.", "3.", "(ক)।", "(১)।", "(ক).", "৬৬ক।", "৬৬। (১)।", "৩.১."],
)
def test_marker_merges_with_the_following_sentence(marker: str) -> None:
    text = f"আগের কথা। {marker} কেউ বই ছিঁড়বেন না। শেষ।"
    assert bangla.split_sentences(text) == [
        "আগের কথা।",
        f"{marker} কেউ বই ছিঁড়বেন না।",
        "শেষ।",
    ]


@pytest.mark.parametrize("marker", ["(ক)", "(১)"])
def test_marker_without_terminator_stays_with_its_sentence(marker: str) -> None:
    text = f"{marker} কেউ বই ছিঁড়বেন না।"
    assert bangla.split_sentences(text) == [text]


def test_marker_on_its_own_line_keeps_original_text() -> None:
    assert bangla.split_sentences("৬৬।\nবই ফেরত দিন।") == ["৬৬।\nবই ফেরত দিন।"]


def test_marker_with_nothing_after_it_is_kept() -> None:
    assert bangla.split_sentences("শেষ। ৬৬।") == ["শেষ।", "৬৬।"]


def test_number_at_the_end_of_a_sentence_is_not_a_marker() -> None:
    assert bangla.split_sentences("দেখুন ধারা ৬৬। শেষ।") == ["দেখুন ধারা ৬৬।", "শেষ।"]


def test_extra_abbreviations_extend_the_builtin_ones() -> None:
    language = BanglaLanguage(extra_abbreviations=["প্রফে."])
    text = "প্রফে. রহমান ও ডা. করিম এলেন।"
    assert language.split_sentences(text) == [text]
    assert len(bangla.split_sentences(text)) == 2


def test_normalize_uses_the_enabled_steps() -> None:
    assert bangla.normalize("ধারা  ৬৬।") == "ধারা 66."
    assert BanglaLanguage(steps=["digits"]).normalize("ধারা  ৬৬।") == "ধারা  66।"


@pytest.mark.parametrize("code", ["bn", "bn-BD", "bn-latn"])
def test_registered_for_bangla_codes(code: str) -> None:
    assert isinstance(default_registry().get(code), BanglaLanguage)


def test_english_is_not_bangla() -> None:
    assert not isinstance(default_registry().get("en"), BanglaLanguage)
