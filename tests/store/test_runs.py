import asyncio
import json
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from ragdiff.adapters.base import Adapter, TargetError
from ragdiff.adapters.http import HttpAdapter
from ragdiff.adapters.python import PythonAdapter
from ragdiff.checks.base import CheckResult, CheckStatus
from ragdiff.config import HttpTarget, load_config
from ragdiff.redact import Redactor
from ragdiff.store.runs import (
    ResponseRecord,
    ResultRecord,
    RunInfo,
    RunMeta,
    RunStore,
    StoreError,
)

NOW = datetime(2026, 12, 15, 12, 22, tzinfo=UTC)
CHECK = CheckResult(
    name="citation", status=CheckStatus.PASS, score=0.97, detail='"৫০" → "50"', metrics={"a": 1.0}
)
RESPONSES = [
    ResponseRecord(case_id="c1", response={"answer": "উত্তর\u2028x", "n": 1}, latency_ms=12.5),
    ResponseRecord(case_id="c2", error="no response within 60 seconds", latency_ms=60000),
]
RESULTS = [ResultRecord(case_id="c1", checks=[CHECK]), ResultRecord(case_id="c2", checks=[])]


def info(tag: str = "base", **fields: Any) -> RunInfo:
    values = {
        "tag": tag,
        "created_at": NOW,
        "git_sha": "abc123",
        "dataset_path": "datasets/golden.jsonl",
        "dataset_hash": "d" * 64,
        "config_hash": "c" * 64,
        "ragdiff_version": "0.1.0",
        **fields,
    }
    return RunInfo.model_validate(values)


@pytest.fixture
def store(tmp_path: Path) -> RunStore:
    return RunStore(tmp_path / ".ragdiff")


def save(
    store: RunStore,
    run: RunInfo,
    responses: Sequence[ResponseRecord],
    results: Sequence[ResultRecord],
    *,
    overwrite: bool = False,
) -> RunMeta:
    writer = store.start(run, overwrite=overwrite)
    for response, result in zip(responses, results, strict=True):
        writer.add(response, result)
    return writer.finish(record.case_id for record in responses).meta


def folders(store: RunStore) -> list[str]:
    return sorted(path.name for path in store.runs.iterdir())


# Saving and loading


def test_round_trip(store: RunStore) -> None:
    saved = save(store, info(filters=["fees"]), RESPONSES, RESULTS)
    run = store.load("base")
    assert run.meta == saved
    assert run.meta.filters == ["fees"]
    assert run.responses == RESPONSES
    assert run.results == RESULTS


def test_layout_on_disk(store: RunStore) -> None:
    meta = save(store, info(), RESPONSES, RESULTS)
    assert meta.run_id == "20261215T122200Z-base"
    folder = store.runs / meta.run_id
    assert sorted(path.name for path in folder.iterdir()) == [
        "meta.json",
        "responses.jsonl",
        "results.jsonl",
    ]
    assert set(json.loads((folder / "meta.json").read_text("utf-8"))) == {
        "run_id",
        "tag",
        "created_at",
        "git_sha",
        "dataset_path",
        "dataset_hash",
        "config_hash",
        "config",
        "config_files",
        "ragdiff_version",
        "filters",
        "judge_model",
        "prompt_versions",
        "duration_s",
        "redactions",
    }
    lines = (folder / "responses.jsonl").read_bytes().split(b"\n")
    assert len(lines) == 3 and lines[-1] == b""
    assert b"\r" not in lines[0]
    assert "উত্তর" in lines[0].decode("utf-8")


def test_run_id_uses_utc(store: RunStore) -> None:
    dhaka = NOW.astimezone(timezone(timedelta(hours=6)))
    assert save(store, info(created_at=dhaka), [], []).run_id == "20261215T122200Z-base"


def test_text_that_is_not_valid_unicode_is_still_saved(store: RunStore) -> None:
    broken = ResponseRecord(case_id="c1", response=json.loads('{"answer": "a \\ud800"}'))
    save(store, info(), [broken], RESULTS[:1])
    assert store.load("base").responses == [broken]


def test_fields_from_newer_versions_are_ignored(store: RunStore) -> None:
    meta = save(store, info(), RESPONSES, RESULTS)
    for name in ("meta.json", "results.jsonl"):
        path = store.runs / meta.run_id / name
        path.write_text(path.read_text("utf-8").replace("{", '{"future": 1, ', 1), "utf-8")
    assert store.load("base").results == RESULTS


# Tags


@pytest.mark.parametrize("tag", ["base", "v1.2_rc-3", "A"])
def test_valid_tags(store: RunStore, tag: str) -> None:
    store.check_tag(tag)


@pytest.mark.parametrize("tag", ["", "a b", "../x", "a/b", "a\\b", "ক", "a\n", "a:b"])
def test_invalid_tags(store: RunStore, tag: str) -> None:
    message = "use only letters, digits, '.', '_' and '-'"
    with pytest.raises(StoreError, match=message):
        store.check_tag(tag)
    with pytest.raises(StoreError, match=message):
        save(store, info(tag), [], [])
    assert not store.runs.exists()


def test_used_tag_needs_overwrite(store: RunStore) -> None:
    save(store, info(), RESPONSES, RESULTS)
    expected = "tag 'base' is already used by run 20261215T122200Z-base (use --overwrite)"
    with pytest.raises(StoreError) as error:
        store.check_tag("base")
    assert str(error.value) == expected
    with pytest.raises(StoreError, match="already used"):
        save(store, info(), [], [])
    store.check_tag("base", overwrite=True)
    store.check_tag("other")


@pytest.mark.parametrize("later", [timedelta(0), timedelta(hours=1)])
def test_overwrite_replaces_only_that_tag(store: RunStore, later: timedelta) -> None:
    save(store, info(), RESPONSES, RESULTS)
    save(store, info("base-2"), RESPONSES, RESULTS)
    new = save(store, info(created_at=NOW + later), [], [], overwrite=True)
    assert store.load("base").responses == []
    assert store.load("base-2").responses == RESPONSES
    assert folders(store) == sorted([new.run_id, "20261215T122200Z-base-2"])


def test_failed_overwrite_keeps_the_old_run(
    store: RunStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    save(store, info(), RESPONSES, RESULTS)

    def full_disk(*args: object) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(Path, "rename", full_disk)
    with pytest.raises(StoreError, match="cannot save run: No space left on device; what was"):
        save(store, info(created_at=NOW + timedelta(1)), [], [], overwrite=True)
    assert store.load("base").responses == RESPONSES
    assert folders(store) == [".incomplete-20261216T122200Z-base", "20261215T122200Z-base"]


# Writing as cases finish


def test_cases_are_on_disk_before_the_run_is_finished(store: RunStore) -> None:
    writer = store.start(info())
    writer.add(RESPONSES[1], RESULTS[1])
    folder = store.runs / ".incomplete-20261215T122200Z-base"
    assert writer.folder == folder
    assert json.loads((folder / "meta.json").read_text("utf-8"))["tag"] == "base"
    for name in ("responses.jsonl", "results.jsonl"):
        assert json.loads((folder / name).read_text("utf-8"))["case_id"] == "c2"


def test_incomplete_run_is_invisible_and_kept(store: RunStore) -> None:
    store.start(info()).add(RESPONSES[0], RESULTS[0])
    assert store.list_runs() == []
    store.check_tag("base")
    with pytest.raises(StoreError, match="no run tagged 'base'"):
        store.load("base")
    meta = save(store, info(), RESPONSES, RESULTS)
    assert folders(store) == [".incomplete-20261215T122200Z-base", meta.run_id]
    assert store.load("base").responses == RESPONSES


def test_finished_files_are_in_dataset_order(store: RunStore) -> None:
    writer = store.start(info())
    for response, result in reversed(list(zip(RESPONSES, RESULTS, strict=True))):
        writer.add(response, result)
    finished = writer.finish(["c1", "c2"], 1.5)
    run = store.load("base")
    assert run == finished and run.meta.duration_s == 1.5
    assert (run.responses, run.results) == (RESPONSES, RESULTS)
    assert folders(store) == [run.meta.run_id]


def test_briefly_locked_folder_is_retried(store: RunStore, monkeypatch: pytest.MonkeyPatch) -> None:
    rename, failures = Path.rename, iter([True, True, False])

    def locked(self: Path, target: Path) -> Path:
        if next(failures):
            raise PermissionError(13, "Access is denied")
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", locked)
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    save(store, info(), RESPONSES, RESULTS)
    assert store.load("base").responses == RESPONSES


def test_failed_write_says_where_the_rest_is(
    store: RunStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    writer = store.start(info())

    def full_disk(*args: object) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(Path, "open", full_disk)
    with pytest.raises(StoreError) as error:
        writer.add(RESPONSES[0], RESULTS[0])
    assert str(error.value) == (
        f"cannot save run: No space left on device; what was saved so far is in {writer.folder}"
    )


# Finding runs


def test_runs_are_listed_oldest_first(store: RunStore) -> None:
    assert store.list_runs() == []
    save(store, info("new"), [], [])
    save(store, info("old", created_at=NOW - timedelta(1)), [], [])
    assert [meta.tag for meta in store.list_runs()] == ["old", "new"]


def test_incomplete_runs_and_other_files_are_ignored(store: RunStore) -> None:
    save(store, info(), [], [])
    (store.runs / "20261215T130000Z-killed").mkdir()
    (store.runs / "20261215T130000Z-killed" / "responses.jsonl").write_text("{")
    (store.runs / "notes.txt").write_text("x")
    assert [meta.tag for meta in store.list_runs()] == ["base"]
    store.check_tag("killed")


def test_unknown_tag_lists_the_known_ones(store: RunStore) -> None:
    with pytest.raises(StoreError, match=r"^no run tagged 'x' \(no runs yet\)$"):
        store.load("x")
    save(store, info("a"), [], [])
    save(store, info("b"), [], [])
    with pytest.raises(StoreError, match=r"^no run tagged 'x' \(tags: a, b\)$"):
        store.load("x")


@pytest.mark.parametrize("content", [b"{", b"[]", b'{"case_id": 1}', b"\xff"])
@pytest.mark.parametrize("name", ["meta.json", "responses.jsonl", "results.jsonl"])
def test_damaged_file_is_named(store: RunStore, name: str, content: bytes) -> None:
    meta = save(store, info(), RESPONSES, RESULTS)
    path = store.runs / meta.run_id / name
    path.write_bytes(content)
    with pytest.raises(StoreError) as error:
        store.load("base")
    assert str(error.value) == f"{path}: damaged or incompatible; delete its folder to continue"


def test_missing_file_is_named(store: RunStore) -> None:
    meta = save(store, info(), RESPONSES, RESULTS)
    (store.runs / meta.run_id / "results.jsonl").unlink()
    with pytest.raises(StoreError, match=r"results\.jsonl: cannot read"):
        store.load("base")


# Secrets never reach the disk (D27, D78)

SECRETS = {
    "RAG_KEY": "rag-s3cr3t-123",
    "JUDGE_KEY": "judge-s3cr3t-123",
    "OPENAI_API_KEY": "openai-s3cr3t-123",
}


def save_replies(adapter: Adapter, store: RunStore) -> str:
    """Ask two questions, save what came back, and return everything on disk as text."""

    async def ask(question: str) -> ResponseRecord:
        try:
            reply = await adapter.ask(question, "en")
        except TargetError as error:
            return ResponseRecord(case_id=question, error=str(error))
        return ResponseRecord(case_id=question, response=reply.raw)

    async def run() -> list[ResponseRecord]:
        records = [await ask("good"), await ask("bad")]
        await adapter.aclose()
        return records

    good, bad = asyncio.run(run())
    assert good.response is not None and bad.error is not None
    results = [ResultRecord(case_id=record.case_id, checks=[]) for record in (good, bad)]
    save(store, info(), [good, bad], results)
    files = [path for path in store.root.rglob("*") if path.is_file()]
    assert len(files) == 3
    return "".join(path.read_text("utf-8") for path in files)


def assert_redacted(stored: str) -> None:
    assert stored.count("***") >= 2
    for secret in SECRETS.values():
        assert secret not in stored


@respx.mock
def test_http_secrets_never_reach_disk(tmp_path: Path, store: RunStore) -> None:
    path = tmp_path / "ragdiff.yaml"
    path.write_text(
        "dataset: d.jsonl\n"
        "target:\n"
        "  type: http\n"
        "  url: http://rag.test/ask\n"
        '  headers: {Authorization: "Bearer ${RAG_KEY}"}\n'
        'judge: {api_key: "${JUDGE_KEY}"}\n'
    )

    def echo(request: httpx.Request) -> httpx.Response:
        leaked = {**dict(request.headers), "env": SECRETS}
        if b"bad" in request.content:
            return httpx.Response(500, json=leaked)
        return httpx.Response(200, json={"answer": str(SECRETS), "debug": leaked})

    respx.post("http://rag.test/ask").mock(side_effect=echo)
    config = load_config(path)
    assert isinstance(config.target, HttpTarget)
    adapter = HttpAdapter(config.target, SECRETS, Redactor(config, SECRETS))
    assert_redacted(save_replies(adapter, store))


def test_python_secrets_never_reach_disk(
    tmp_path: Path, store: RunStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "leaky_rag.py").write_text(
        f"SECRETS = {SECRETS!r}\n"
        "def answer(question, lang):\n"
        "    if question == 'bad':\n"
        "        raise RuntimeError(f'rejected {SECRETS}')\n"
        "    return {'answer': str(SECRETS), 'env': SECRETS}\n"
    )
    path = tmp_path / "ragdiff.yaml"
    path.write_text("dataset: d.jsonl\ntarget: {type: python, callable: 'leaky_rag:answer'}\n")
    config = load_config(path)
    assert config.target.type == "python"
    adapter = PythonAdapter(config.target, tmp_path, Redactor(config, SECRETS))
    assert_redacted(save_replies(adapter, store))
