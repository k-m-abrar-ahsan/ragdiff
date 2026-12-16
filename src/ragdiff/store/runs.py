"""Save and load runs under `.ragdiff/runs/` (PRD §6.3, D80-D82).

Nothing is redacted here: adapters only return data and messages without secrets (D78).
"""

import json
import re
import shutil
from collections.abc import Iterable
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC
from pathlib import Path
from typing import Any, TypeVar

from pydantic import AwareDatetime, BaseModel, ConfigDict, ValidationError

from ragdiff.checks.base import CheckResult

_TAG = re.compile(r"[A-Za-z0-9._-]+")
_META, _RESPONSES, _RESULTS = "meta.json", "responses.jsonl", "results.jsonl"

T = TypeVar("T", bound=BaseModel)


class StoreError(Exception):
    """A run can't be saved or loaded."""


class _Record(BaseModel):
    """Unknown fields are ignored, so runs from newer versions can be read."""

    model_config = ConfigDict(frozen=True)


class RunInfo(_Record):
    """What is known about a run before it is saved."""

    tag: str
    created_at: AwareDatetime
    git_sha: str | None = None
    dataset_path: str
    dataset_hash: str
    config_hash: str
    ragdiff_version: str
    filters: list[str] = []
    judge_model: str | None = None
    prompt_versions: dict[str, str] = {}


class RunMeta(RunInfo):
    """The contents of `meta.json`."""

    run_id: str


class ResponseRecord(_Record):
    """A line of `responses.jsonl`: the target's JSON, or why there is none."""

    case_id: str
    response: Any = None
    latency_ms: float | None = None
    error: str | None = None


class ResultRecord(_Record):
    """A line of `results.jsonl`."""

    case_id: str
    checks: list[CheckResult]


@dataclass(frozen=True)
class Run:
    """A saved run."""

    meta: RunMeta
    responses: list[ResponseRecord]
    results: list[ResultRecord]


class RunStore:
    """The runs in one `.ragdiff` folder."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.runs = root / "runs"

    def check_tag(self, tag: str, *, overwrite: bool = False) -> None:
        """Raise `StoreError` if a run can't be saved as `tag`. Call it before a long run."""
        if not _TAG.fullmatch(tag):
            raise StoreError(f"invalid tag {tag!r}: use only letters, digits, '.', '_' and '-'")
        if not overwrite:
            for meta in self._tagged(tag):
                raise StoreError(
                    f"tag '{tag}' is already used by run {meta.run_id} (use --overwrite)"
                )

    def save(
        self,
        info: RunInfo,
        responses: Iterable[ResponseRecord],
        results: Iterable[ResultRecord],
        *,
        overwrite: bool = False,
    ) -> RunMeta:
        """Save a finished run. With `overwrite`, then delete earlier runs with its tag."""
        self.check_tag(info.tag, overwrite=overwrite)
        replaced = self._tagged(info.tag)
        folder = None
        try:
            folder = self._new_folder(info)
            meta = RunMeta(**info.model_dump(), run_id=folder.name)
            (folder / _RESPONSES).write_bytes(_to_lines(responses))
            (folder / _RESULTS).write_bytes(_to_lines(results))
            # Last and in one step: a folder without meta.json is an incomplete run.
            unfinished = folder / f"{_META}.tmp"
            unfinished.write_bytes(_to_json(meta, indent=2) + b"\n")
            unfinished.replace(folder / _META)
        except OSError as error:
            if folder is not None:
                shutil.rmtree(folder, ignore_errors=True)
            raise StoreError(f"cannot save run: {error.strerror}") from error
        for old in replaced:
            self._delete(old)
        return meta

    def list_runs(self) -> list[RunMeta]:
        """Return every complete run, oldest first."""
        metas = [_read_meta(path) for path in self.runs.glob(f"*/{_META}")]
        return sorted(metas, key=lambda meta: (meta.created_at, meta.run_id))

    def load(self, tag: str) -> Run:
        """Return the run with this tag. Raises `StoreError` if there is none."""
        found = self._tagged(tag)
        if not found:
            tags = ", ".join(meta.tag for meta in self.list_runs())
            known = f"tags: {tags}" if tags else "no runs yet"
            raise StoreError(f"no run tagged '{tag}' ({known})")
        meta = found[-1]
        folder = self.runs / meta.run_id
        return Run(
            meta,
            _read_lines(folder / _RESPONSES, ResponseRecord),
            _read_lines(folder / _RESULTS, ResultRecord),
        )

    def _tagged(self, tag: str) -> list[RunMeta]:
        return [meta for meta in self.list_runs() if meta.tag == tag]

    def _new_folder(self, info: RunInfo) -> Path:
        self.runs.mkdir(parents=True, exist_ok=True)
        name = f"{info.created_at.astimezone(UTC):%Y%m%dT%H%M%SZ}-{info.tag}"
        folder, number = self.runs / name, 1
        while True:
            try:
                folder.mkdir()
                return folder
            except FileExistsError:  # overwritten within the same second
                number += 1
                folder = self.runs / f"{name}-{number}"

    def _delete(self, meta: RunMeta) -> None:
        folder = self.runs / meta.run_id
        # If a file is in use, the newer run still wins because `load` takes the latest.
        with suppress(OSError):
            (folder / _META).unlink()
            shutil.rmtree(folder)


def _to_json(record: BaseModel, indent: int | None = None) -> bytes:
    data = record.model_dump(mode="json")
    try:
        return json.dumps(data, ensure_ascii=False, indent=indent).encode("utf-8")
    except UnicodeEncodeError:  # half of a surrogate pair, which only an escape can express
        return json.dumps(data, indent=indent).encode("ascii")


def _to_lines(records: Iterable[BaseModel]) -> bytes:
    return b"".join(_to_json(record) + b"\n" for record in records)


def _read(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as error:
        raise StoreError(f"{path}: cannot read: {error.strerror}") from error


def _parse(path: Path, content: bytes, model: type[T]) -> T:
    try:
        return model.model_validate(json.loads(content.decode("utf-8")))
    except (ValueError, ValidationError) as error:
        raise StoreError(
            f"{path}: damaged or incompatible; delete its folder to continue"
        ) from error


def _read_meta(path: Path) -> RunMeta:
    return _parse(path, _read(path), RunMeta)


def _read_lines(path: Path, model: type[T]) -> list[T]:
    # Split on LF only, because U+2028 is legal inside JSON strings.
    return [_parse(path, line, model) for line in _read(path).split(b"\n") if line.strip()]
