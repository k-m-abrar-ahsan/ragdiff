import asyncio
import json
import subprocess
import sys
import textwrap
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from ragdiff.checks.base import CheckResult, CheckStatus, is_crashed
from ragdiff.config import ConfigError, load_config
from ragdiff.dataset.loader import DatasetError
from ragdiff.lang.wordlists import LanguageFileError
from ragdiff.runner import CaseOutcome, Runner, RunReport
from ragdiff.store.runs import RunStore, StoreError

PASS, FAIL, SKIP = CheckStatus.PASS, CheckStatus.FAIL, CheckStatus.SKIP
PYTHON_TARGET = "target: {type: python, callable: 'runner_rag:answer'}"
CASES: list[dict[str, Any]] = [
    {"id": "fee", "question": "fee?", "expected_chunk_ids": ["a"], "tags": ["money"]},
    {"id": "boss", "question": "ক?", "lang": "bn", "type": "unanswerable", "tags": ["staff"]},
    {"id": "limit", "question": "limit?", "tags": ["books", "money"]},
]
RAG = """
    def answer(question, lang):
        if question == "ক?":
            return {"answer": "উল্লেখ নেই।", "contexts": []}
        return {
            "answer": "3 taka",
            "contexts": [{"id": "a", "text": "The fee is 3 taka."}],
            "citations": [{"chunk_id": "a", "quote": "fee is 30 taka"}],
        }
"""


@pytest.fixture(autouse=True)
def restore_imports() -> Iterator[None]:
    path, modules = sys.path.copy(), set(sys.modules)
    yield
    sys.path[:] = path
    for name in set(sys.modules) - modules:
        del sys.modules[name]


@pytest.fixture
def real_git() -> None:
    """Ask for this to look up the commit with git, which is slow."""


@pytest.fixture(autouse=True)
def no_git(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    if "real_git" not in request.fixturenames:
        monkeypatch.setattr("ragdiff.runner._git_sha", lambda folder: None)


class Project:
    """A folder with a config, a dataset and a Python RAG."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.environ: dict[str, str] = {}
        self.store = RunStore(folder / ".ragdiff")
        self.config(PYTHON_TARGET)
        self.rag(RAG)
        self.cases(CASES)

    def config(self, text: str) -> None:
        text = f"dataset: golden.jsonl\n{textwrap.dedent(text)}\n"
        (self.folder / "ragdiff.yaml").write_text(text, encoding="utf-8")

    def rag(self, code: str) -> None:
        (self.folder / "runner_rag.py").write_text(textwrap.dedent(code), encoding="utf-8")

    def cases(self, cases: list[dict[str, Any]]) -> None:
        text = "\n".join(json.dumps(case) for case in cases)
        (self.folder / "golden.jsonl").write_text(text, encoding="utf-8")

    def runner(self, tag: str = "base", **options: Any) -> Runner:
        path = self.folder / "ragdiff.yaml"
        return Runner(load_config(path), path, self.environ, tag=tag, **options)

    def run(self, tag: str = "base", **options: Any) -> RunReport:
        return asyncio.run(self.runner(tag, **options).run())

    def on_disk(self) -> str:
        files = [path for path in self.store.root.rglob("*") if path.is_file()]
        assert files
        return "".join(path.read_text("utf-8") for path in files)


@pytest.fixture
def project(tmp_path: Path) -> Project:
    return Project(tmp_path)


def statuses(checks: list[CheckResult]) -> dict[str, CheckStatus]:
    return {check.name: check.status for check in checks}


# A normal run


def test_run_checks_and_stores_every_case(project: Project) -> None:
    report = project.run()
    assert report.errors == 0 and not report.all_failed and report.warnings == []
    assert [statuses(outcome.result.checks) for outcome in report.outcomes] == [
        {"hit@5": PASS, "citation": FAIL, "refusal": PASS},
        {"hit@5": SKIP, "citation": SKIP, "refusal": PASS},
        {"hit@5": SKIP, "citation": FAIL, "refusal": PASS},
    ]
    run = project.store.load("base")
    assert run == report.run
    assert run.responses == [outcome.response for outcome in report.outcomes]
    assert run.results == [outcome.result for outcome in report.outcomes]
    assert run.responses[0].response["answer"] == "3 taka"
    assert run.responses[0].latency_ms is not None and run.responses[0].latency_ms >= 0


def test_meta_describes_the_run(project: Project) -> None:
    runner = project.runner(only_tags=["money"])
    meta = asyncio.run(runner.run()).run.meta
    assert meta.dataset_path == "golden.jsonl"
    assert meta.dataset_hash == runner.dataset.hash
    assert meta.filters == ["money"]
    assert meta.duration_s is not None and 0 <= meta.duration_s < 30
    assert meta.config["target"]["callable"] == "runner_rag:answer"
    assert len(meta.config_hash) == 64
    assert project.folder.name not in meta.model_dump_json()


def test_contents_of_language_files_are_part_of_the_config_hash(project: Project) -> None:
    project.config(f"{PYTHON_TARGET}\nlanguages: {{bn: {{boilerplate: {{extra: b.txt}}}}}}")
    words = project.folder / "b.txt"
    words.write_text("one")
    first = project.run("first").run.meta
    words.write_text("two")
    second = project.run("second").run.meta
    assert first.config == second.config
    assert first.config_hash != second.config_hash
    assert first.config_files.keys() == second.config_files.keys() == {"b.txt"}
    assert first.config_files != second.config_files


@pytest.mark.usefixtures("real_git")
def test_git_commit_is_recorded(project: Project) -> None:
    def git(*args: str) -> str:
        command = ["git", "-C", str(project.folder), "-c", "user.name=t", "-c", "user.email=t@t"]
        return subprocess.run([*command, *args], capture_output=True, text=True, check=True).stdout

    git("init")
    assert project.run("no-commits").run.meta.git_sha is None
    git("commit", "--allow-empty", "--no-gpg-sign", "-m", "x")
    assert project.run().run.meta.git_sha == git("rev-parse", "HEAD").strip()


@pytest.mark.usefixtures("real_git")
def test_git_not_installed(project: Project, monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(*args: object, **kwargs: object) -> None:
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", missing)
    assert project.run().run.meta.git_sha is None


def test_only_tags(project: Project) -> None:
    report = project.run(only_tags=["staff", "books"])
    assert [outcome.case.id for outcome in report.outcomes] == ["boss", "limit"]


def test_check_settings_are_used(project: Project) -> None:
    project.config(f"{PYTHON_TARGET}\nchecks: {{retrieval: {{k: 2}}}}")
    assert "hit@2" in statuses(project.run().outcomes[0].result.checks)


@respx.mock
def test_http_target(project: Project) -> None:
    project.config("target: {type: http, url: 'http://rag.test/ask'}")
    respx.post("http://rag.test/ask").respond(json={"answer": "3 taka"})
    assert project.run().errors == 0


# Problems found before any question is sent


def test_mistakes_are_found_before_the_run(project: Project) -> None:
    with pytest.raises(StoreError, match="invalid tag"):
        project.runner("a b")
    with pytest.raises(DatasetError, match="no case has any of the tags: x, y"):
        project.runner(only_tags=["x", "y"])
    project.config(PYTHON_TARGET.replace(":answer", ":nope"))
    with pytest.raises(ConfigError, match="has no 'nope'"):
        project.runner()
    project.config(f"{PYTHON_TARGET}\nlanguages: {{bn: {{boilerplate: {{extra: no.txt}}}}}}")
    with pytest.raises(LanguageFileError, match=r"no\.txt"):
        project.runner()
    (project.folder / "golden.jsonl").unlink()
    with pytest.raises(DatasetError, match="cannot read dataset"):
        project.runner()
    assert not project.store.root.exists()


def test_used_tag(project: Project) -> None:
    project.run()
    with pytest.raises(StoreError, match="already used"):
        project.runner()
    first = project.store.load("base").meta
    second = project.run(overwrite=True).run.meta
    assert first.run_id != second.run_id
    assert project.store.list_runs() == [second]


# Problems during the run


def test_a_failing_case_does_not_stop_the_others(project: Project) -> None:
    project.rag("""
        def answer(question, lang):
            if question == "fee?":
                raise KeyError("question")
            return {"answer": "4 books"}
    """)
    report = project.run()
    failed, *others = report.outcomes
    assert report.errors == 1 and not report.all_failed
    assert failed.response.error == "callable raised KeyError: 'question'"
    assert failed.response.response is None
    assert [(check.name, check.status, check.detail) for check in failed.result.checks] == [
        ("hit@5", SKIP, "target error"),
        ("citation", SKIP, "target error"),
        ("refusal", SKIP, "target error"),
    ]
    assert all(outcome.response.error is None for outcome in others)
    assert "in answer" in failed.tracebacks[0]
    assert "Traceback" not in project.on_disk()


def test_every_case_failing(project: Project) -> None:
    project.rag("def answer(q, l): return None")
    report = project.run()
    assert report.errors == 3 and report.all_failed
    assert len(project.store.load("base").responses) == 3


@respx.mock
def test_unexpected_exception_only_fails_its_case(project: Project) -> None:
    # YAML reads this as a date, which httpx can't send as JSON.
    project.config("target: {type: http, url: 'http://rag.test/ask', body: {day: 2026-01-01}}")
    report = project.run()
    assert report.all_failed
    assert (report.outcomes[0].response.error or "").startswith("unexpected error: TypeError:")


def test_crashing_check_is_reported_and_the_others_still_run(
    project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: object) -> CheckResult:
        raise ZeroDivisionError("oops")

    monkeypatch.setattr("ragdiff.runner.check_citations", broken)
    outcome = project.run().outcomes[0]
    hit, citation, refusal = outcome.result.checks
    assert is_crashed(citation) and not is_crashed(hit)
    assert citation.detail == "check crashed: ZeroDivisionError: oops"
    assert (hit.status, citation.status, refusal.status) == (PASS, SKIP, PASS)
    assert "ZeroDivisionError" in outcome.tracebacks[0]


def test_stopped_run_keeps_finished_cases_in_the_incomplete_folder(project: Project) -> None:
    class Stop(Exception):
        pass

    def stop(outcome: CaseOutcome) -> None:
        raise Stop

    project.config(f"{PYTHON_TARGET}\nconcurrency: 1")
    with pytest.raises(Stop):
        asyncio.run(project.runner().run(stop))
    (folder,) = project.store.runs.iterdir()
    assert folder.name.startswith(".incomplete-")
    assert len((folder / "responses.jsonl").read_text("utf-8").splitlines()) >= 1
    assert project.store.list_runs() == []


# Concurrency


@pytest.mark.parametrize("limit", [1, 3])
def test_concurrency_is_limited_and_results_keep_dataset_order(
    project: Project, limit: int
) -> None:
    project.config(f"{PYTHON_TARGET}\nconcurrency: {limit}")
    project.cases([{"id": str(n), "question": str(n)} for n in range(9)])
    project.rag("""
        import asyncio
        running = peak = 0
        async def answer(question, lang):
            global running, peak
            running += 1
            peak = max(peak, running)
            await asyncio.sleep(0.001 * (9 - int(question)))
            running -= 1
            return {"answer": question}
    """)
    seen: list[str] = []
    report = asyncio.run(project.runner().run(lambda outcome: seen.append(outcome.case.id)))
    assert sys.modules["runner_rag"].peak == limit
    assert sorted(seen) == [outcome.case.id for outcome in report.outcomes]
    stored = project.store.load("base").responses
    assert [record.response["answer"] for record in stored] == [str(n) for n in range(9)]


def test_timed_out_sync_calls_do_not_starve_later_cases(project: Project) -> None:
    project.config("""
        target: {type: python, callable: 'runner_rag:answer', timeout_s: 0.5}
        concurrency: 40
    """)
    # More stuck calls than Python's default number of threads (at most 32).
    project.cases([{"id": str(n), "question": "stuck" if n < 40 else "ok"} for n in range(41)])
    project.rag("""
        import threading
        release = threading.Event()
        def answer(question, lang):
            if question == "stuck":
                release.wait(20)
            return {"answer": question}
    """)
    runner = project.runner()

    async def run() -> RunReport:
        try:
            return await runner.run()
        finally:
            sys.modules["runner_rag"].release.set()

    report = asyncio.run(run())
    assert report.errors == 40
    assert report.outcomes[40].response.error is None


# Secrets


@respx.mock
def test_secrets_never_reach_disk_and_are_reported(project: Project) -> None:
    project.environ = {"RAG_KEY": "rag-s3cr3t-123", "DB_PASSWORD": "postgres-pw"}
    project.config("""
        target:
          type: http
          url: http://rag.test/ask
          headers: {Authorization: "Bearer ${RAG_KEY}", X-Api-Key: typed-s3cr3t}
          body: {question: "{question}", note: postgres-pw}
    """)

    def echo(request: httpx.Request) -> httpx.Response:
        text = f"{dict(request.headers)} postgres-pw"
        if b"limit" in request.content:
            return httpx.Response(500, text=text)
        return httpx.Response(200, json={"answer": text})

    respx.post("http://rag.test/ask").mock(side_effect=echo)
    report = project.run()
    stored = project.on_disk()
    for secret in ("rag-s3cr3t-123", "typed-s3cr3t", "postgres-pw"):
        assert secret not in stored
    assert "Bearer ${RAG_KEY}" in stored
    (warning,) = report.warnings
    assert warning.startswith("target.headers.X-Api-Key has a secret typed into")
    counts = project.store.load("base").meta.redactions
    assert counts == {"DB_PASSWORD": 2, "RAG_KEY": 2, "target.headers.X-Api-Key": 2}
