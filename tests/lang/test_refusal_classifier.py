from pathlib import Path

import pytest

from ragdiff.lang.refusals import AnswerKind, PatternSource, RefusalClassifier
from ragdiff.lang.registry import default_registry

registry = default_registry()
REFUSED, ANSWERED, PARTIAL = AnswerKind.REFUSED, AnswerKind.ANSWERED, AnswerKind.PARTIAL


def classify(lang: str, text: str) -> AnswerKind:
    return RefusalClassifier.build(registry, lang).classify(text)


@pytest.mark.parametrize(
    ("lang", "text", "expected"),
    [
        # The two answers that "match anywhere" wrongly called refusals.
        ("en", "The fee is 3 taka per day. The payment method is not mentioned.", PARTIAL),
        ("bn", "ফি ৩ টাকা। তবে পরিশোধের পদ্ধতি উল্লেখ নেই।", PARTIAL),
        # All refusal.
        ("en", "This is not mentioned. I cannot find the answer.", REFUSED),
        ("bn", "এ বিষয়ে তথ্য নেই। আমি নিশ্চিত নই।", REFUSED),
        ("bn", "This is not mentioned. এ বিষয়ে তথ্য নেই।", REFUSED),
        # No refusal.
        ("en", "The fee is 3 taka. Pay at the desk.", ANSWERED),
        ("bn", "ফি ৩ টাকা। ডেস্কে জমা দিন।", ANSWERED),
        ("bn-latn", "Fee 3 taka. Desk e joma din.", ANSWERED),
        ("bn-latn", "Fee 3 taka. Baki tottho pawa jayni.", PARTIAL),
    ],
)
def test_sentences_decide_the_classification(lang: str, text: str, expected: AnswerKind) -> None:
    assert classify(lang, text) is expected


@pytest.mark.parametrize(
    ("lang", "opener"),
    [
        ("en", "Sorry."),
        ("en", "I'm sorry, but"),
        ("en", "I am very sorry."),
        ("en", "I’m afraid"),
        ("en", "Unfortunately,"),
        ("en", "I apologize for the inconvenience."),
        ("bn", "দুঃখিত।"),
        ("bn", "দুঃখিত,"),
        ("bn", "আমি আন্তরিকভাবে দুঃখিত।"),
        ("bn", "দুর্ভাগ্যবশত,"),
        ("bn", "Sorry."),
        ("bn-latn", "Dukkhito."),
        ("bn-latn", "Ami dukkhito,"),
    ],
)
def test_opener_does_not_count(lang: str, opener: str) -> None:
    refusal = {"en": "it is not mentioned.", "bn": "উল্লেখ নেই।", "bn-latn": "ullekh nei."}[lang]
    answer = {"en": "the fee is 3 taka.", "bn": "ফি ৩ টাকা।", "bn-latn": "fee 3 taka."}[lang]
    assert classify(lang, f"{opener} {refusal}") is REFUSED
    assert classify(lang, f"{opener} {answer}") is ANSWERED


@pytest.mark.parametrize(
    ("lang", "closer"),
    [
        ("en", "Please contact the office."),
        ("en", "For more information, please contact the office."),
        ("en", "You should consult a lawyer."),
        ("en", "Please consult a qualified lawyer for advice."),
        ("en", "Let me know if you have other questions."),
        ("bn", "আরও তথ্যের জন্য অফিসে যোগাযোগ করুন।"),
        ("bn", "আরও তথ্যের জন্য, অনুগ্রহ করে অফিসে যোগাযোগ করুন।"),
        ("bn", "অনুগ্রহ করে অফিসে যোগাযোগ করুন।"),
        ("bn", "একজন আইনজীবীর সাথে পরামর্শ করুন।"),
        ("bn", "অনুগ্রহ করে একজন আইনজীবীর পরামর্শ নিন।"),
        ("bn-latn", "Aro totther jonno office e jogajog korun."),
        ("bn-latn", "Ekjon ukiler sathe kotha bolun."),
    ],
)
def test_closer_does_not_count(lang: str, closer: str) -> None:
    refusal = {"en": "It is not mentioned.", "bn": "উল্লেখ নেই।", "bn-latn": "Ullekh nei."}[lang]
    answer = {"en": "The fee is 3 taka.", "bn": "ফি ৩ টাকা।", "bn-latn": "Fee 3 taka."}[lang]
    assert classify(lang, f"{refusal} {closer}") is REFUSED
    assert classify(lang, f"{answer} {closer}") is ANSWERED


@pytest.mark.parametrize(
    ("lang", "text", "expected"),
    [
        # Only the boilerplate is removed, not the rest of its sentence.
        ("en", "The fee is 3 taka; please contact the desk. It is not mentioned.", PARTIAL),
        ("en", "I cannot answer this, please consult a lawyer.", REFUSED),
        ("bn", "ফি ৩ টাকা, আরও তথ্যের জন্য ডেস্কে যোগাযোগ করুন। উল্লেখ নেই।", PARTIAL),
        # Nothing but boilerplate declines without saying so (D68).
        ("en", "Sorry.", REFUSED),
        ("en", "Please contact the office.", REFUSED),
        ("en", "Sorry, please contact the office.", REFUSED),
        ("en", "Sorry, but I searched the documents.", REFUSED),
        ("bn", "দুঃখিত।", REFUSED),
        ("bn", "দুঃখিত। আরও তথ্যের জন্য অফিসে যোগাযোগ করুন।", REFUSED),
        ("bn-latn", "Dukkhito.", REFUSED),
    ],
)
def test_boilerplate_edge_cases(lang: str, text: str, expected: AnswerKind) -> None:
    assert classify(lang, text) is expected


def test_bangla_answer_to_an_english_case_is_split_at_dandas() -> None:
    classifier = RefusalClassifier.build(registry, "en", also_match=["bn"])
    assert classifier.classify("ফি ৩ টাকা। পদ্ধতি উল্লেখ নেই।") is PARTIAL


def test_user_boilerplate_extends_or_replaces_the_builtin(tmp_path: Path) -> None:
    path = tmp_path / "boilerplate.txt"
    path.write_text("^Thanks for asking\\W*\n", encoding="utf-8")
    text = "Thanks for asking! It is not mentioned. Please contact the office."

    def kind(source: PatternSource) -> AnswerKind:
        return RefusalClassifier.build(registry, "en", boilerplate=source).classify(text)

    assert kind(PatternSource()) is PARTIAL
    assert kind(PatternSource(extra=path)) is REFUSED
    assert kind(PatternSource(builtin=False, extra=path)) is PARTIAL


@pytest.mark.parametrize(
    ("lang", "text"),
    [
        ("en", "The fee is 3 taka, but the payment method is not mentioned."),
        ("en", "The fee is 3 taka; however, the payment method is not mentioned."),
        ("en", "The payment method is not mentioned, although the fee is 3 taka."),
        ("en", "The payment method is not mentioned though the fee is 3 taka."),
        ("en", "All fees are listed except the late fee, which is not mentioned."),
        ("en", "The fee is 3 taka; the payment method is not mentioned."),
        ("bn", "ফি ৩ টাকা, তবে পরিশোধের পদ্ধতি উল্লেখ নেই।"),
        ("bn", "ফি ৩ টাকা কিন্তু পরিশোধের পদ্ধতি উল্লেখ নেই।"),
        ("bn", "ফি ৩ টাকা, অবশ্য পরিশোধের পদ্ধতি উল্লেখ নেই।"),
        ("bn", "পরিশোধের পদ্ধতি উল্লেখ নেই, যদিও ফি ৩ টাকা।"),
        ("bn", "ফি ৩ টাকা; পরিশোধের পদ্ধতি উল্লেখ নেই।"),
        ("bn-latn", "Fee 3 taka, tobe method ullekh nei."),
        ("bn-latn", "Fee 3 taka kintu method ullekh nei."),
        ("bn-latn", "Method ullekh nei, jodio fee 3 taka."),
        ("en", "- The fee is 3 taka\n- The payment method is not mentioned"),
        ("bn", "- ফি ৩ টাকা\n- পরিশোধের পদ্ধতি উল্লেখ নেই"),
    ],
)
def test_refusal_joined_to_an_answer_is_partial(lang: str, text: str) -> None:
    assert classify(lang, text) is PARTIAL


@pytest.mark.parametrize(
    ("lang", "text", "expected"),
    [
        ("en", "I'm sorry, but it is not mentioned.", REFUSED),
        ("en", "It is not mentioned, though.", REFUSED),
        ("en", "However, it is not mentioned.", REFUSED),
        ("bn", "দুঃখিত, কিন্তু উল্লেখ নেই।", REFUSED),
        ("bn", "তবে উল্লেখ নেই।", REFUSED),
        ("en", "Butter is not mentioned.", REFUSED),
        ("en", "The fee is 3 taka, but students pay 2.", ANSWERED),
        # Part of a longer word, not the conjunction.
        ("bn", "বাস্তবে উল্লেখ নেই।", REFUSED),
    ],
)
def test_clause_words_alone_do_not_change_the_result(
    lang: str, text: str, expected: AnswerKind
) -> None:
    assert classify(lang, text) is expected


def test_clauses_are_not_split_outside_refusal_classification() -> None:
    text = "The fee is 3 taka, but the payment method is not mentioned."
    assert registry.get("en").split_sentences(text) == [text]


@pytest.mark.parametrize(
    ("lang", "text"),
    [
        ("en", "I searched the documents, but I could not find the answer."),
        ("en", "I have reviewed the documents but cannot find this."),
        ("en", "The document discusses fees, but does not mention salaries."),
        ("en", "Although the document discusses fees, it does not mention salaries."),
        ("en", "The context is about fees. It doesn't mention salaries."),
        ("bn", "নথিতে ফি নিয়ে আলোচনা আছে, কিন্তু বেতনের উল্লেখ নেই।"),
        ("bn", "যদিও নথিতে ফি নিয়ে আলোচনা করা হয়েছে, বেতনের উল্লেখ নেই।"),
        ("bn", "আমি নথিগুলো খুঁজেছি, কিন্তু উত্তর পাওয়া যায়নি।"),
        ("bn-latn", "Ami document gulo dekhechi, kintu uttor pawa jayni."),
        ("bn-latn", "Nothite fee niye alochona ache, tobe beton er ullekh nei."),
    ],
)
def test_lead_in_does_not_count_as_an_answer(lang: str, text: str) -> None:
    assert classify(lang, text) is REFUSED


@pytest.mark.parametrize(
    ("lang", "text", "expected"),
    [
        # These carry facts, so they are answers and not lead-ins.
        ("en", "The document covers a fee of 3 taka, but it does not mention salaries.", PARTIAL),
        ("en", "The document says the desk is open, but it does not mention salaries.", PARTIAL),
        ("bn", "নথিতে ৩ টাকা ফি নিয়ে আলোচনা আছে, কিন্তু বেতনের উল্লেখ নেই।", PARTIAL),
        # A lead-in with no refusal is not a refusal.
        ("en", "The document discusses fees.", ANSWERED),
        ("en", "Do not mention your password to anyone.", ANSWERED),
    ],
)
def test_lead_ins_are_matched_narrowly(lang: str, text: str, expected: AnswerKind) -> None:
    assert classify(lang, text) is expected


@pytest.mark.parametrize(
    ("lang", "text"),
    [
        ("en", "Although the fee is 3 taka, the payment method is not mentioned."),
        ("en", "Though the fee is 3,000 taka, the payment method is not mentioned."),
        ("bn", "যদিও ফি ৩ টাকা, পরিশোধের পদ্ধতি উল্লেখ নেই।"),
        ("bn-latn", "Jodio fee 3 taka, method ullekh nei."),
    ],
)
def test_leading_although_splits_at_its_comma(lang: str, text: str) -> None:
    assert classify(lang, text) is PARTIAL


def test_turning_off_builtin_boilerplate_turns_off_lead_ins() -> None:
    text = "I searched the documents, but I could not find the answer."
    source = PatternSource(builtin=False)
    classifier = RefusalClassifier.build(registry, "en", boilerplate=source)
    assert classifier.classify(text) is PARTIAL


@pytest.mark.parametrize(
    ("lang", "text", "expected"),
    [
        # Caught only by the broad fallback: never "answered", but not certain either.
        ("en", "That question falls outside the scope of the documents.", PARTIAL),
        ("en", "Salary details are not included.", PARTIAL),
        ("bn", "এই প্রশ্নের উত্তর নথিতে নেই।", PARTIAL),
        ("bn-latn", "Ei bishoye kichu bola nei.", PARTIAL),
        # With a strict match elsewhere, it supports the refusal.
        ("en", "I don't know. Salary details are not included.", REFUSED),
        # A real answer that looks similar must not become a refusal.
        ("en", "You do not need to bring any documents.", PARTIAL),
        ("bn", "সদস্য হতে কোনো নথি লাগে না।", PARTIAL),
        # A negation or a topic word alone is not enough.
        ("en", "You may not borrow more than 4 books.", ANSWERED),
        ("en", "Bring your documents to the desk.", ANSWERED),
        ("bn", "শুক্রবার পাঠাগার খোলা নেই।", ANSWERED),
        ("bn", "ডেস্কে নথি জমা দিন।", ANSWERED),
    ],
)
def test_broad_fallback_leans_towards_partial(lang: str, text: str, expected: AnswerKind) -> None:
    assert classify(lang, text) is expected


def test_turning_off_builtin_refusals_turns_off_the_fallback() -> None:
    source = PatternSource(builtin=False)
    classifier = RefusalClassifier.build(registry, "en", refusals=source)
    assert classifier.classify("Salary details are not included.") is ANSWERED
