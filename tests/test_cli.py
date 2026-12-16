import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Iterator
from importlib.metadata import version
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from typer.testing import CliRunner, Result

from ragdiff.cli import app
from ragdiff.config import HttpTarget, load_config

runner = CliRunner()
URL = "http://rag.test/ask"
TARGET = f"target:\n  type: http\n  url: {URL}\n"
GOOD = {
    "answer": "১৪ দিন।",
    "contexts": [{"id": "a", "text": "t"}],
    "citations": [{"chunk_id": "a"}, {"chunk_id": "a", "quote": "t"}],
}


@pytest.fixture(autouse=True)
def in_empty_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.chdir(tmp_path)
    path, modules = sys.path.copy(), set(sys.modules)
    yield
    sys.path[:] = path
    for name in set(sys.modules) - modules:
        del sys.modules[name]


def run(*args: str, code: int = 0) -> Result:
    result = runner.invoke(app, list(args))
    assert result.exit_code == code, (result.output, result.exception)
    return result


def project(config: str = TARGET, *cases: dict[str, Any]) -> None:
    """Write a config and dataset to the current folder."""
    Path("ragdiff.yaml").write_text(f"dataset: d.jsonl\n{config}", encoding="utf-8")
    cases = cases or ({"id": "c1", "question": "কত দিন?", "lang": "bn"},)
    Path("d.jsonl").write_text("\n".join(json.dumps(case) for case in cases), encoding="utf-8")


def test_help_exits_zero() -> None:
    assert "Usage" in run("--help").output


def test_version_matches_package_metadata() -> None:
    assert run("--version").output.strip() == f"ragdiff {version('ragdiff')}"


def test_unknown_option_exits_two() -> None:
    run("--no-such-option", code=2)


# init


def test_init_creates_files_that_validate_without_warnings() -> None:
    output = run("init").output
    assert output.splitlines()[:4] == [
        "created ragdiff.yaml",
        "created datasets/golden.jsonl",
        "created datasets/README.md",
        "created .gitignore with .ragdiff/",
    ]
    assert Path(".gitignore").read_bytes() == b".ragdiff/\n"
    output = run("validate").output
    assert "3 cases" in output
    assert "Warning" not in output


def test_commented_examples_in_the_starter_config_are_valid() -> None:
    run("init")
    text = Path("ragdiff.yaml").read_text("utf-8")
    http, python = text.split("# Example: call a Python function instead.")
    example = re.compile(r"^  # ( *(?!Example)[\w-]+:.*)$", re.MULTILINE)
    Path("http.yaml").write_text(example.sub(r"  \1", http), "utf-8")
    target = load_config(Path("http.yaml")).target
    assert isinstance(target, HttpTarget)
    assert target.headers == {"Authorization": "Bearer ${RAG_API_KEY}"}
    assert target.response_map.citations_item.quote == "excerpt"

    lines = [line[2:] for line in python.splitlines()[1:] if line.startswith("# ")]
    Path("python.yaml").write_text("\n".join(["dataset: d.jsonl", *lines]), "utf-8")
    assert load_config(Path("python.yaml")).target.type == "python"


def test_init_never_changes_existing_files() -> None:
    Path("datasets").mkdir()
    mine = {"ragdiff.yaml": "mine 1", "datasets/README.md": "mine 2"}
    for name, text in mine.items():
        Path(name).write_text(text)
    output = run("init").output
    assert "skipped ragdiff.yaml (already exists)" in output
    assert "created datasets/golden.jsonl" in output
    assert "skipped datasets/README.md (already exists)" in output
    for name, text in mine.items():
        assert Path(name).read_text() == text


def test_init_twice_changes_nothing() -> None:
    run("init")
    before = {path: path.read_bytes() for path in Path().rglob("*") if path.is_file()}
    output = run("init").output
    assert output.count("skipped") == 4 and "created" not in output
    assert {path: path.read_bytes() for path in Path().rglob("*") if path.is_file()} == before


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (b"", b".ragdiff/\n"),
        (b"*.pyc\n", b"*.pyc\n.ragdiff/\n"),
        (b"*.pyc", b"*.pyc\n.ragdiff/\n"),
        (b"a\r\nb", b"a\r\nb\r\n.ragdiff/\r\n"),
        (b"# .ragdiff/\n", b"# .ragdiff/\n.ragdiff/\n"),
        (b".ragdiff/", b".ragdiff/"),
        (b"a\r\n/.ragdiff\r\n", b"a\r\n/.ragdiff\r\n"),
    ],
)
def test_init_adds_the_run_folder_to_gitignore_once(before: bytes, after: bytes) -> None:
    Path(".gitignore").write_bytes(before)
    run("init")
    assert Path(".gitignore").read_bytes() == after


def test_init_next_to_another_config_path() -> None:
    run("--config", "evals/rag.yaml", "init")
    assert Path("evals/rag.yaml").exists()
    assert Path("evals/datasets/golden.jsonl").exists()
    assert Path("evals/.gitignore").exists()
    assert list(Path().iterdir()) == [Path("evals")]
    run("--config", "evals/rag.yaml", "validate")


def test_init_reports_a_file_it_cannot_create() -> None:
    Path("datasets").write_text("a file, not a folder")
    assert "Error: cannot create" in run("init", code=2).stderr


# validate


def test_validate_summary() -> None:
    project(
        TARGET,
        {"id": "1", "question": "?", "expected_chunk_ids": ["a"]},
        {"id": "2", "question": "?", "lang": "bn", "expected_chunk_ids": ["b"]},
        {"id": "3", "question": "?", "lang": "bn", "type": "unanswerable"},
        {"id": "4", "question": "?", "lang": "bn", "type": "trick", "must_refuse": True},
    )
    assert run("validate").output.splitlines() == [
        "Config ragdiff.yaml: OK",
        "Dataset d.jsonl: 4 cases",
        "  by type: answerable 2, unanswerable 1, trick 1",
        "  by lang: bn 3, en 1",
        "  with expected_chunk_ids: 2",
        "  must_refuse: 2",
    ]


def test_validate_warns_about_gaps_and_typed_secrets_but_passes() -> None:
    project(
        TARGET + "  headers: {Authorization: typed-s3cr3t}\n", {"id": "1", "question": "?", "x": 1}
    )
    output = run("validate").output
    assert "Warning: no case has must_refuse" in output
    assert "Warning: no case has expected_chunk_ids" in output
    assert "Warning: target.headers.Authorization has a secret typed into" in output
    assert "unknown field 'x'" in output
    assert "typed-s3cr3t" not in output


def test_many_warnings_are_cut() -> None:
    project(TARGET, *({"id": str(n), "question": "?", "x": 1} for n in range(30)))
    output = run("validate").output
    assert output.count("Warning: ") == 20
    assert "... and 12 more warnings" in output


def test_validate_without_a_config() -> None:
    result = run("validate", code=2)
    assert "Error: ragdiff.yaml not found (run ragdiff init to create one)" in result.stderr


def test_validate_reports_dataset_and_language_problems_together() -> None:
    project(TARGET + "languages: {bn: {refusal_patterns: {extra: no.txt}}}\n", {"id": "1"})
    errors = run("validate", code=2).stderr
    assert "question: Field required" in errors
    assert "no.txt: cannot read file" in errors


def test_validate_reports_config_problems() -> None:
    project("target: {type: http}\nnope: 1\n")
    errors = run("validate", code=2).stderr
    assert "target.url: Field required" in errors and "nope: unknown key" in errors


# validate --ping


@respx.mock
def test_ping_sends_only_the_first_question() -> None:
    project(TARGET, {"id": "c1", "question": "কত দিন?"}, {"id": "c2", "question": "second"})
    route = respx.post(URL).respond(json=GOOD)
    lines = run("validate", "--ping").output.splitlines()
    assert route.call_count == 1
    assert json.loads(route.calls.last.request.content) == {"question": "কত দিন?"}
    start = next(n for n, line in enumerate(lines) if line.startswith("Ping: the target replied"))
    assert lines[start + 1 :] == [
        '  answer: OK, "১৪ দিন।"',
        "  contexts: OK, 1 item",
        "  citations: OK, 2 items",
    ]


@respx.mock
def test_validate_without_ping_sends_nothing() -> None:
    project()
    route = respx.post(URL).respond(json=GOOD)
    run("validate")
    assert route.call_count == 0


@respx.mock
def test_ping_names_every_setting_to_fix() -> None:
    project()
    respx.post(URL).respond(
        json={"text": "a", "contexts": [{"id": "a", "content": "t"}], "citations": {"a": 1}}
    )
    output = run("validate", "--ping", code=2).output
    assert "answer: PROBLEM, response has no 'answer'; fix target.response_map.answer" in output
    assert (
        "contexts: PROBLEM, response has no 'contexts.0.text'; "
        "fix target.response_map.contexts_item.text" in output
    )
    assert (
        "citations: PROBLEM, response field 'citations' should be a list, got object; "
        "fix target.response_map.citations" in output
    )
    assert "Top-level keys in the response: text, contexts, citations" in output


@respx.mock
def test_ping_passes_without_the_optional_fields() -> None:
    project()
    respx.post(URL).respond(json={"answer": " ", "sources": []})
    output = run("validate", "--ping").output
    assert "answer: OK, but empty" in output
    assert "contexts: not returned, so the retrieval and citation checks will be skipped" in output
    assert "(if the target returns them, set target.response_map.contexts)" in output
    assert "(if the target returns them, set target.response_map.citations)" in output
    assert "Top-level keys in the response: answer, sources" in output


def test_ping_python_target_does_not_mention_response_map() -> None:
    project("target: {type: python, callable: 'cli_rag:answer'}\n")
    Path("cli_rag.py").write_text("def answer(q, l): return {'text': q}")
    output = run("validate", "--ping", code=2).output
    assert "answer: PROBLEM, response has no 'answer'\n" in output
    assert "response_map" not in output


@respx.mock
@pytest.mark.parametrize("secret", ["long-s3cr3t-value", "pin42"])
@pytest.mark.parametrize("status", [200, 500])
def test_ping_never_prints_header_values(
    secret: str, status: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_KEY", secret)
    project(TARGET + '  headers: {Authorization: "Bearer ${RAG_KEY}", X-Token: typed77}\n')

    def echo(request: httpx.Request) -> httpx.Response:
        text = f"{request.headers['authorization']} {request.headers['x-token']}"
        return httpx.Response(status, json={"answer": text, text: 1})

    respx.post(URL).mock(side_effect=echo)
    result = run("validate", "--ping", code=0 if status == 200 else 2)
    assert "***" in result.output
    for value in (secret, "typed77"):
        assert value not in result.output + result.stderr


def test_ping_with_an_unset_variable() -> None:
    project(TARGET + '  headers: {Authorization: "${NOT_SET_ANYWHERE}"}\n')
    errors = run("validate", "--ping", code=2).stderr
    assert "environment variable NOT_SET_ANYWHERE is not set" in errors


def test_ping_failure() -> None:
    project()
    with respx.mock:
        respx.post(URL).mock(side_effect=httpx.ConnectError)
        output = run("validate", "--ping", code=2).output
    assert "Ping failed for case 'c1' after" in output
    assert "could not connect to rag.test" in output


def test_ping_does_not_wait_for_a_stuck_function() -> None:
    project("target: {type: python, callable: 'stuck_rag:answer', timeout_s: 0.2}\n")
    Path("stuck_rag.py").write_text("import time\ndef answer(q, l): time.sleep(60)")
    started = time.monotonic()
    result = subprocess.run(
        [sys.executable, "-c", "from ragdiff.cli import app; app()", "validate", "--ping"],
        capture_output=True,
        env={**os.environ, "PYTHONUTF8": "1"},
        check=False,
        timeout=50,
    )
    assert time.monotonic() - started < 30
    assert result.returncode == 2
    assert b"no response within 0.2 seconds" in result.stdout
    assert b"Warning: 1 timed-out call was still running" in result.stderr
