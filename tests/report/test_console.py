import io
import os
import subprocess
import sys
from datetime import UTC, datetime
from typing import Any

import pytest

from ragdiff.checks.base import CheckResult, CheckStatus, crashed, skipped
from ragdiff.report.console import make_console, print_run
from ragdiff.report.summary import percentile
from ragdiff.store.runs import ResponseRecord, ResultRecord, Run, RunMeta

PASS, FAIL, SKIP = CheckStatus.PASS, CheckStatus.FAIL, CheckStatus.SKIP
HINT = "Some characters can't be shown here"


def meta(**fields: Any) -> RunMeta:
    return RunMeta.model_validate(
        {
            "run_id": "20261215T122200Z-base",
            "tag": "base",
            "created_at": datetime(2026, 12, 15, tzinfo=UTC),
            "dataset_path": "golden.jsonl",
            "dataset_hash": "3f2a91bc" + "0" * 56,
            "config_hash": "c" * 64,
            "ragdiff_version": "0.1.0",
            "duration_s": 12.34,
            **fields,
        }
    )


def check(name: str, status: CheckStatus, detail: str = "", **metrics: float) -> CheckResult:
    score = {PASS: 1.0, FAIL: 0.0, SKIP: None}[status]
    return CheckResult(name=name, status=status, score=score, detail=detail, metrics=metrics)


def run_of(*cases: tuple[ResponseRecord, list[CheckResult]], **fields: Any) -> Run:
    return Run(
        meta(**fields),
        [response for response, _ in cases],
        [ResultRecord(case_id=response.case_id, checks=checks) for response, checks in cases],
    )


def answered(case_id: str, latency_ms: float = 100) -> ResponseRecord:
    return ResponseRecord(case_id=case_id, response={"answer": "a"}, latency_ms=latency_ms)


def show(run: Run, *warnings: str, show_all: bool = False, encoding: str = "utf-8") -> str:
    buffer = io.BytesIO()
    stream = io.TextIOWrapper(buffer, encoding=encoding, newline="\n")
    print_run(make_console(stream), run, warnings, show_all=show_all)
    stream.flush()
    return buffer.getvalue().decode(encoding)


def mixed_run() -> Run:
    recall = {"recall@5": 0.5, "mrr@5": 1.0}
    return run_of(
        (
            answered("fee", 100),
            [
                check("hit@5", PASS, **recall),
                check("citation", FAIL, "a: cited chunk not retrieved"),
                check("refusal", PASS, "answered"),
            ],
        ),
        (
            answered("boss", 300),
            [
                check("hit@5", FAIL, "expected b, not retrieved", **{"recall@5": 0, "mrr@5": 0}),
                crashed("citation", "ZeroDivisionError"),
                check("refusal", SKIP, "partial: partial refusal, ambiguous", ambiguous=1),
            ],
        ),
        (
            answered("blank", 200),
            [
                skipped("hit@5", "no ids"),
                skipped("citation", "none"),
                check("refusal", FAIL, "empty answer", empty=1),
            ],
        ),
        (
            ResponseRecord(case_id="down", error="could not connect to rag.test", latency_ms=9999),
            [skipped(name, "target error") for name in ("hit@5", "citation", "refusal")],
        ),
    )


def test_whole_report() -> None:
    assert show(mixed_run(), "Something to know") == (
        "Run base: 4 cases in 12.3 s, dataset 3f2a91bc\n"
        "\n"
        "Check        Passed   Failed   Skipped   Average score\n"
        "hit@5             1        1         2            0.50\n"
        "  recall@5                                        0.25\n"
        "  mrr@5                                           0.50\n"
        "citation          0        1         3            0.00\n"
        "refusal           1        1         2            0.50\n"
        "\n"
        "Target errors: 1\n"
        "Ambiguous partial refusals: 1\n"
        "Empty answers: 1\n"
        "Crashed checks: 1\n"
        "Latency: p50 200 ms, p95 290 ms (3 answers)\n"
        "\n"
        "Failing cases: 3 (3 failed checks)\n"
        "  hit@5\n"
        "    boss  expected b, not retrieved\n"
        "  citation\n"
        "    fee  a: cited chunk not retrieved\n"
        "  refusal\n"
        "    blank  empty answer\n"
        "\n"
        "Errors: 2\n"
        "  target error\n"
        "    down  could not connect to rag.test\n"
        "  citation\n"
        "    boss  check crashed: ZeroDivisionError\n"
        "\n"
        "Warnings\n"
        "  Something to know\n"
    )


def test_clean_run_has_no_problem_sections() -> None:
    output = show(run_of((answered("a"), [check("refusal", PASS)])))
    assert "Run base: 1 case in" in output
    assert "Target errors: 0\nAmbiguous partial refusals: 0\nEmpty answers: 0\n" in output
    for heading in ("Failing", "Errors:", "Warnings", "PARTIAL RUN"):
        assert heading not in output


def test_every_case_failing_has_no_latency_or_average() -> None:
    error = ResponseRecord(case_id="a", error="down", latency_ms=5)
    output = show(run_of((error, [skipped("refusal", "target error")])))
    assert "Latency" not in output
    assert output.splitlines()[3].split() == ["refusal", "0", "0", "1", "-"]


def test_filtered_run_has_a_banner() -> None:
    output = show(run_of((answered("a"), []), filters=["fees", "staff"]))
    assert output.splitlines()[1] == "PARTIAL RUN (--only-tags fees,staff)"


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (0.04, " in 0.0 s,"),
        (59.96, " in 1 min 0 s,"),
        (125, " in 2 min 5 s,"),
        (7260, " in 2 h 1 min,"),
        (None, "1 case, dataset"),
    ],
)
def test_duration(seconds: float | None, expected: str) -> None:
    assert expected in show(run_of((answered("a"), []), duration_s=seconds))


def test_latency_units() -> None:
    assert "p50 1.5 s, p95 1.5 s (1 answer)" in show(run_of((answered("a", 1520), [])))


@pytest.mark.parametrize(
    ("values", "p50", "p95"),
    [([7], 7, 7), ([1, 2], 1.5, 1.95), ([5, 1, 3], 3, 4.8), (list(range(101)), 50, 95)],
)
def test_percentile(values: list[float], p50: float, p95: float) -> None:
    assert percentile(values, 50) == pytest.approx(p50)
    assert percentile(values, 95) == pytest.approx(p95)


def test_stored_redactions_are_shown() -> None:
    run = run_of((answered("a"), []), redactions={"DB_PASSWORD": 14, "RAG_KEY": 1})
    assert show(run).endswith(
        "Warnings\n"
        "  DB_PASSWORD's value was redacted 14 times in the target's responses\n"
        "  RAG_KEY's value was redacted once in the target's responses\n"
        "  If a redacted value isn't a secret, add its name to redaction.ignore_env\n"
    )


# Long lists


def failing(count: int) -> Run:
    return run_of(
        *(
            (answered(f"c{n:02}"), [check("hit@5", FAIL, "x"), check("refusal", FAIL, "y")])
            for n in range(count)
        )
    )


def test_at_most_20_failures_are_listed_sorted_by_check() -> None:
    lines = show(failing(15)).splitlines()
    start = lines.index("Failing cases: 15 (30 failed checks)")
    assert lines[start + 1] == "  hit@5"
    assert lines[start + 17] == "  refusal"
    assert lines[start + 23 :] == ["  ... and 10 more (use --all)"]


def test_all_shows_every_failure() -> None:
    output = show(failing(15), show_all=True)
    assert output.count("    c") == 30
    assert "more" not in output


def test_exactly_20_failures_hide_nothing() -> None:
    assert "more" not in show(failing(10))


def test_long_details_are_cut_to_one_line() -> None:
    detail = "line one\nline two " + "x" * 300
    line = show(run_of((answered("a"), [check("citation", FAIL, detail)]))).splitlines()[-1]
    assert line.startswith("    a  line one line two xxx")
    assert line.endswith("x…")
    assert len(line) == len("    a  ") + 201


def test_cutting_does_not_split_a_bangla_letter_from_its_vowel_sign() -> None:
    detail = "x" * 199 + "কি" + "y" * 50
    line = show(run_of((answered("a"), [check("citation", FAIL, detail)]))).splitlines()[-1]
    assert line.endswith("x…")


def test_markup_and_control_characters_in_stored_text_are_harmless() -> None:
    checks = [check("citation", FAIL, "[bold]x[/nope] \x1b[31mred \ud800")]
    output = show(run_of((answered("[red]id"), checks)))
    assert "    [red]id  [bold]x[/nope] [31mred" in output
    assert "\x1b" not in output


# Consoles that can't show Bangla


def bangla_run() -> Run:
    return run_of((answered("ফি-১"), [check("citation", FAIL, '"৫০" → "৯৫০"')]))


def test_bangla_is_printed_as_is_when_possible() -> None:
    output = show(bangla_run())
    assert 'ফি-১  "৫০" → "৯৫০"' in output
    assert HINT not in output


@pytest.mark.parametrize("encoding", ["cp1252", "cp437", "ascii"])
def test_old_code_page_gets_one_hint_and_question_marks(encoding: str) -> None:
    output = show(bangla_run(), encoding=encoding)
    assert output.splitlines()[0].startswith(HINT)
    assert output.count(HINT) == 1
    assert '??-?  "??" ? "???"' in output


def test_no_hint_when_the_code_page_can_show_everything() -> None:
    assert HINT not in show(mixed_run(), encoding="cp437")


def test_real_process_with_an_old_code_page_does_not_crash() -> None:
    script = """
from tests.report.test_console import bangla_run
from ragdiff.report.console import make_console, print_run
print_run(make_console(), bangla_run())
"""
    environ = {**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0"}
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, env=environ, cwd=root, check=False
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.decode("cp1252").startswith(HINT)
