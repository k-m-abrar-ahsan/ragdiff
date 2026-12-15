"""Accuracy of refusal classification on labelled answers (PRD D55).

`source` says where an example came from: `synthetic-tuned` ones had rules written for them, so
they only guard against regressions; `synthetic-fresh` ones were first tried unseen.
"""

import json
from collections import Counter
from pathlib import Path

from ragdiff.lang.refusals import AnswerKind, RefusalClassifier
from ragdiff.lang.registry import default_registry

LABELS = Path(__file__).parents[1] / "fixtures" / "refusal_labels.jsonl"
MIN_ACCURACY = 0.90


def report(results: list[tuple[str, str, str]]) -> str:
    """Show a confusion matrix and every mistake, as (label, predicted, example)."""
    counts = Counter((label, predicted) for label, predicted, _ in results)
    lines = ["", "label \\ got".ljust(12) + "".join(kind.rjust(10) for kind in AnswerKind)]
    for label in AnswerKind:
        row = "".join(str(counts[label, predicted]).rjust(10) for predicted in AnswerKind)
        lines.append(label.ljust(12) + row)
    lines += [f"{label} -> {got}: {text}" for label, got, text in results if label != got]
    return "\n".join(lines)


def test_refusal_classification_accuracy() -> None:
    registry = default_registry()
    results = []
    for line in LABELS.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        predicted = RefusalClassifier.build(registry, row["lang"]).classify(row["text"])
        results.append((AnswerKind(row["label"]), predicted, f"[{row['lang']}] {row['text']}"))

    accuracy = sum(label == predicted for label, predicted, _ in results) / len(results)
    assert accuracy >= MIN_ACCURACY, f"accuracy {accuracy:.1%}{report(results)}"

    missed = [r for r in results if r[:2] == (AnswerKind.REFUSED, AnswerKind.ANSWERED)]
    assert not missed, f"{len(missed)} refusals read as answers{report(results)}"
