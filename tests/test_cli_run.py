import json
import os
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from typer.testing import CliRunner, Result

from ragdiff.cli import app
from ragdiff.report.json import write_json

URL = "http://rag.test/ask"
PYTHON_TARGET = "target: {type: python, callable: 'run_rag:answer'}\n"
CASES: list[dict[str, Any]] = [
    {
        "id": "fee",
        "question": "ফি কত?",
        "lang": "bn",
        "expected_chunk_ids": ["a"],
        "tags": ["fees"],
    },
    {"id": "boss", "question": "salary?", "type": "unanswerable", "tags": ["staff"]},
]
RAG = """
def answer(question, lang):
    if lang == "bn":
        return {
            "answer": "৩ টাকা।",
            "contexts": [{"id": "a", "text": "ফি প্রতিদিন ৩ টাকা।"}],
            "citations": [{"chunk_id": "a", "quote": "ফি প্রতিদিন ৩০ টাকা"}],
        }
    return {"answer": "It is not mentioned.", "contexts": []}
"""


@pytest.fixture(autouse=True)
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.chdir(tmp_path)
    # Starting git for every run is slow, and test_runner.py covers it.
    monkeypatch.setattr("ragdiff.runner._git_sha", lambda folder: None)
    path, modules = sys.path.copy(), set(sys.modules)
    write(PYTHON_TARGET, RAG)
    yield
    sys.path[:] = path
    for name in set(sys.modules) - modules:
        del sys.modules[name]


def write(config: str, rag: str = RAG, cases: list[dict[str, Any]] = CASES) -> None:
    Path("ragdiff.yaml").write_text(f"dataset: d.jsonl\n{config}", encoding="utf-8")
    Path("run_rag.py").write_text(rag, encoding="utf-8")
    Path("d.jsonl").write_text("\n".join(json.dumps(case) for case in cases), encoding="utf-8")


def run(*args: str, code: int = 0) -> Result:
    result = CliRunner().invoke(app, list(args))
    assert result.exit_code == code, (result.stdout, result.stderr, result.exception)
    return result


def process(*args: str, **environ: str) -> "subprocess.CompletedProcess[bytes]":
    """Run ragdiff as a real process."""
    return subprocess.run(
        [sys.executable, "-c", "from ragdiff.cli import app; app()", *args],
        capture_output=True,
        env={**os.environ, **environ},
        check=False,
        timeout=50,
    )


def stored() -> str:
    files = [path for path in Path(".ragdiff").rglob("*") if path.is_file()]
    assert len(files) >= 3
    return "".join(path.read_text("utf-8") for path in files)


# run


def test_run_prints_the_report_and_where_it_is_saved() -> None:
    result = run("run", "--tag", "base")
    lines = result.stdout.splitlines()
    assert lines[0].startswith("Run base: 2 cases in ")
    assert "quote altered" in result.stdout
    assert lines[-2].startswith("Saved in ")
    assert Path(lines[-2].removeprefix("Saved in "), "meta.json").exists()
    assert lines[-1] == "View again: ragdiff show base"
    assert result.stderr == ""


def test_failing_checks_exit_zero_and_show_prints_the_same_report() -> None:
    report = run("run", "--tag", "base").stdout
    shown = run("show", "base").stdout
    assert "Failing cases: 1" in shown
    assert report.startswith(shown)


def test_only_tags_is_marked_as_partial() -> None:
    output = run("run", "--tag", "a", "--only-tags", "fees, x").stdout
    assert "PARTIAL RUN (--only-tags fees,x)" in output
    errors = run("run", "--tag", "b", "--only-tags", "x", code=2).stderr
    assert "no case has any of the tags: x" in errors
    run("run", "--tag", "c", "--only-tags", " , ", code=2)


def test_tag_is_required_unique_and_replaceable() -> None:
    run("run", code=2)
    run("run", "--tag", "base")
    assert "already used" in run("run", "--tag", "base", code=2).stderr
    run("run", "--tag", "base", "--overwrite")
    assert len(list(Path(".ragdiff/runs").iterdir())) == 1


def test_judge_warning_only_when_a_judge_is_configured_and_wanted() -> None:
    message = "Warning: the judge isn't available yet"
    assert message not in run("run", "--tag", "a").stderr
    write(PYTHON_TARGET + "judge: {enabled: true}\n")
    assert message in run("run", "--tag", "b").stderr
    assert message not in run("run", "--tag", "c", "--no-judge").stderr


def test_every_case_failing_exits_two_but_is_saved() -> None:
    write(PYTHON_TARGET, "def answer(q, l): raise KeyError('question')")
    result = run("run", "--tag", "base", code=2)
    assert "Target errors: 2" in result.stdout
    assert "Error: every case had an error" in result.stderr
    assert "Target errors: 2" in run("show", "base").stdout


def test_problems_before_the_run_exit_two() -> None:
    Path("d.jsonl").unlink()
    assert "cannot read dataset" in run("run", "--tag", "a", code=2).stderr
    Path("ragdiff.yaml").unlink()
    assert "ragdiff.yaml not found" in run("run", "--tag", "a", code=2).stderr


def test_all_lists_every_failure() -> None:
    cases = [{"id": f"c{n}", "question": "?", "must_refuse": True} for n in range(25)]
    write(PYTHON_TARGET, "def answer(q, l): return {'answer': 'It is 5.'}", cases)
    assert "... and 5 more (use --all)" in run("run", "--tag", "a").stdout
    assert "more (use" not in run("run", "--tag", "b", "--all").stdout
    assert "... and 5 more (use --all)" in run("show", "a").stdout
    assert "more (use" not in run("show", "a", "--all").stdout


def test_results_are_next_to_the_config() -> None:
    Path("evals").mkdir()
    for name in ("ragdiff.yaml", "run_rag.py", "d.jsonl"):
        Path(name).rename(Path("evals", name))
    run("--config", "evals/ragdiff.yaml", "run", "--tag", "base")
    assert Path("evals/.ragdiff").exists() and not Path(".ragdiff").exists()
    assert "Run base" in run("--config", "evals/ragdiff.yaml", "show", "base").stdout


# --verbose


def test_verbose_prints_tracebacks_to_stderr_only() -> None:
    write(
        PYTHON_TARGET,
        "def answer(q, l):\n    if l != 'bn': raise KeyError('x')\n    return {'answer': 'a'}",
    )
    quiet = run("run", "--tag", "a")
    assert "Traceback" not in quiet.stdout + quiet.stderr
    loud = run("--verbose", "run", "--tag", "b")
    assert "Case 'boss':\nTraceback (most recent call last):" in loud.stderr
    assert "Traceback" not in loud.stdout + stored()


def test_verbose_works_before_and_after_every_command() -> None:
    write(PYTHON_TARGET, "def answer(q, l): raise KeyError('question')")
    for n, args in enumerate((["--verbose", "run"], ["run", "--verbose"])):
        assert "Traceback" in run(*args, "--tag", f"t{n}", code=2).stderr
    assert "Traceback" in run("validate", "--ping", "--verbose", code=2).stderr
    run("show", "t0", "--verbose")
    run("init", "--verbose")


def test_verbose_import_error() -> None:
    write(PYTHON_TARGET, "raise ValueError('bad setup')")
    assert "Traceback" not in run("run", "--tag", "a", code=2).stderr
    errors = run("--verbose", "run", "--tag", "a", code=2).stderr
    assert "Traceback" in errors and errors.rstrip().endswith("ValueError: bad setup")


def test_verbose_ping() -> None:
    write(PYTHON_TARGET, "def answer(q, l): raise KeyError('question')")
    assert "Traceback" not in run("validate", "--ping", code=2).stderr
    assert "Traceback" in run("--verbose", "validate", "--ping", code=2).stderr


# --format json


def test_json_has_the_run_summary_and_every_case() -> None:
    result = run("run", "--tag", "base", "--only-tags", "fees", "--format", "json")
    data = json.loads(result.stdout)
    assert list(data) == ["run", "summary", "cases"]
    assert data["run"]["tag"] == "base" and data["run"]["filters"] == ["fees"]
    assert data["summary"]["cases"] == 1
    assert data["summary"]["checks"]["citation"] == {
        "passed": 0,
        "failed": 1,
        "skipped": 0,
        "average_score": 0.0,
        "metrics": {},
    }
    assert data["summary"]["checks"]["hit@5"]["metrics"] == {"recall@5": 1.0, "mrr@5": 1.0}
    (case,) = data["cases"]
    assert (case["case_id"], case["error"]) == ("fee", None)
    assert [check["status"] for check in case["checks"]] == ["pass", "fail", "pass"]
    assert "View again: ragdiff show base" in result.stderr
    assert json.loads(run("show", "base", "--format", "json").stdout) == data


def test_json_warnings_go_to_stderr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RUN_TEST_PASSWORD", "mentioned")
    write(PYTHON_TARGET + "judge: {enabled: true}\n", cases=[{**CASES[1], "extra": 1}])
    result = run("run", "--tag", "base", "--format", "json")
    assert json.loads(result.stdout)["run"]["redactions"] == {"RUN_TEST_PASSWORD": 1}
    for text in ("judge isn't available", "unknown field 'extra'", "RUN_TEST_PASSWORD's value was"):
        assert f"{text}" in result.stderr


@pytest.mark.parametrize("encoding", ["cp1252", "utf-16", "ascii"])
def test_json_is_utf8_whatever_the_code_page(encoding: str) -> None:
    run("run", "--tag", "base")
    result = process("show", "base", "--format", "json", PYTHONIOENCODING=encoding, PYTHONUTF8="0")
    assert result.returncode == 0, result.stderr
    assert "ফি".encode() not in result.stdout  # answers are not included
    data = json.loads(result.stdout.decode("utf-8"))
    assert '"৩" → "৩০"' in data["cases"][0]["checks"][1]["detail"]
    assert "৩০".encode() in result.stdout and b"\\u" not in result.stdout
    assert b"\r" not in result.stdout


def test_json_survives_half_a_surrogate_pair(capfdbinary: pytest.CaptureFixture[bytes]) -> None:
    write_json({"a": "ফি \ud800"})
    output = capfdbinary.readouterr().out
    assert "ফি".encode() in output
    assert json.loads(output) == {"a": "ফি \ud800"}


# --output


def test_output_writes_the_same_json_to_a_file() -> None:
    result = run("run", "--tag", "base", "--format", "json", "--output", "run.json")
    assert result.stdout == ""
    assert "Wrote run.json" in result.stderr and "View again" in result.stderr
    content = Path("run.json").read_bytes()
    assert "৩০".encode() in content and b"\\u" not in content and b"\r" not in content
    assert content.decode("utf-8") == run("show", "base", "--format", "json").stdout

    Path("show.json").write_text("old")
    run("show", "base", "--format", "json", "-o", "show.json")
    assert Path("show.json").read_bytes() == content
    run("show", "--format", "json", "-o", "list.json")
    assert json.loads(Path("list.json").read_bytes())["runs"][0]["tag"] == "base"


@pytest.mark.parametrize(
    "args",
    [["-o", "x.json"], ["--format", "json", "-o", "no/x.json"], ["--format", "json", "-o", "."]],
)
def test_bad_output_stops_before_the_run(args: list[str]) -> None:
    run("run", "--tag", "base", *args, code=2)
    assert not Path(".ragdiff").exists() and not Path("x.json").exists()
    run("show", *args, code=2)


def test_run_is_kept_if_the_file_cannot_be_written(monkeypatch: pytest.MonkeyPatch) -> None:
    write_bytes = Path.write_bytes

    def full(path: Path, data: bytes) -> int:
        if path.name == "x.json":
            raise OSError(28, "No space left on device")
        return write_bytes(path, data)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "write_bytes", full)
        args = ("--format", "json", "-o", "x.json")
        result = run("run", "--tag", "base", *args, code=2)
    assert "Error: cannot write x.json: No space left on device" in result.stderr
    assert "Saved in " in result.stderr
    run("show", "base")


# show


def test_show_without_a_tag_lists_finished_runs_newest_first() -> None:
    assert "No runs yet. Start one with: ragdiff run --tag NAME" in run("show").stdout
    run("run", "--tag", "first")
    run("run", "--tag", "second", "--only-tags", "fees")
    for tag, created in (("first", "2026-12-15T08:05:00Z"), ("second", "2026-12-16T09:30:00Z")):
        (path,) = Path(".ragdiff/runs").glob(f"*-{tag}/meta.json")
        meta = json.loads(path.read_text("utf-8"))
        path.write_text(json.dumps({**meta, "created_at": created}), "utf-8")
    Path(".ragdiff/runs/.incomplete-20261217T000000Z-third").mkdir()

    assert [line.split() for line in run("show").stdout.splitlines()] == [
        ["Tag", "Created", "Cases"],
        ["second", "2026-12-16", "09:30", "UTC", "1", "PARTIAL", "(fees)"],
        ["first", "2026-12-15", "08:05", "UTC", "2"],
    ]
    runs = json.loads(run("show", "--format", "json").stdout)["runs"]
    assert [(r["tag"], r["cases"], r["partial"], r["filters"]) for r in runs] == [
        ("second", 1, True, ["fees"]),
        ("first", 2, False, []),
    ]


def test_show_unknown_tag() -> None:
    run("run", "--tag", "base")
    assert "Error: no run tagged 'nope' (tags: base)" in run("show", "nope", code=2).stderr


def test_show_works_without_the_config() -> None:
    run("run", "--tag", "base")
    Path("ragdiff.yaml").unlink()
    assert "Run base" in run("show", "base").stdout


# Stuck and stopped runs

SLOW = """
import time
def answer(question, lang):
    if lang != "bn":
        time.sleep(60)
    return {"answer": "৩ টাকা।"}
"""


@pytest.mark.parametrize("format", ["console", "json"])
def test_run_does_not_wait_for_stuck_calls(format: str) -> None:
    write("target: {type: python, callable: 'run_rag:answer', timeout_s: 0.3}\n", SLOW)
    started = time.monotonic()
    result = process("run", "--tag", "base", "--format", format, PYTHONUTF8="1")
    assert time.monotonic() - started < 30
    assert result.returncode == 0, result.stderr
    assert b"Warning: 1 timed-out call was still running" in result.stderr
    if format == "json":
        assert json.loads(result.stdout)["summary"]["target_errors"] == 1
    else:
        assert b"View again: ragdiff show base" in result.stdout
    assert "Target errors: 1" in run("show", "base").stdout


def test_stopping_a_run_says_where_the_finished_cases_are() -> None:
    write(PYTHON_TARGET, "def answer(q, l):\n    raise KeyboardInterrupt")
    errors = run("run", "--tag", "base", code=2).stderr
    assert "Error: stopped. Finished cases are in " in errors
    assert ".incomplete-" in errors


# Secrets never reach the disk or the screen (D27, D78)


@respx.mock
@pytest.mark.parametrize("output", ["console", "json"])
def test_http_secrets_through_the_real_command(
    output: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    secrets = {
        "RAG_KEY": "rag-s3cr3t-123",
        "RUN_JUDGE": "judge-s3cr3t-123",
        "X_TOKEN": "x-s3cr3t-123",
    }
    for name, value in secrets.items():
        monkeypatch.setenv(name, value)
    write(
        f"target:\n  type: http\n  url: {URL}\n"
        '  headers: {Authorization: "Bearer ${RAG_KEY}", X-Api-Key: typed-s3cr3t-123}\n'
        'judge: {api_key: "${RUN_JUDGE}"}\n'
    )

    def echo(request: httpx.Request) -> httpx.Response:
        leak = {"headers": dict(request.headers), "env": secrets}
        if b"salary" in request.content:
            return httpx.Response(500, json=leak)
        context = {"id": "a", "text": str(leak)}
        return httpx.Response(200, json={"answer": str(leak), "contexts": [context], **leak})

    respx.post(URL).mock(side_effect=echo)
    result = run("--verbose", "run", "--tag", "base", "--format", output)
    shown = run("show", "base", "--format", output).stdout
    everything = stored() + result.stdout + result.stderr + shown
    assert "***" in everything and "Bearer ${RAG_KEY}" in everything
    for value in (*secrets.values(), "typed-s3cr3t-123"):
        assert value not in everything


def test_python_secrets_through_the_real_command(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RUN_TEST_API_KEY", "python-s3cr3t-123")
    rag = """
import os
def answer(question, lang):
    key = os.environ["RUN_TEST_API_KEY"]
    if lang != "bn":
        raise RuntimeError(f"rejected {key}") from ValueError(key)
    return {"answer": key, "debug": [key]}
"""
    write(PYTHON_TARGET, rag)
    result = run("--verbose", "run", "--tag", "base", "--all")
    assert "RuntimeError: rejected ***" in result.stderr
    everything = stored() + result.stdout + result.stderr
    assert "python-s3cr3t-123" not in everything
    assert "RUN_TEST_API_KEY's value was redacted 2 times" in result.stdout
