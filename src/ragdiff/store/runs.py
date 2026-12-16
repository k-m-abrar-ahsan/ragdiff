"""Save and load runs under `.ragdiff/runs/` (PRD §6.3, D80-D83, D86).

Nothing is redacted here: adapters only return data and messages without secrets (D78).
"""

import itertools
import json
import re
import shutil
import time
from collections.abc import Iterable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC
from pathlib import Path
from typing import Any, TypeVar

from pydantic import AwareDatetime, BaseModel, ConfigDict, ValidationError

from ragdiff.checks.base import CheckResult

_TAG = re.compile(r"[A-Za-z0-9._-]+")
_INCOMPLETE = ".incomplete-"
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
    config: dict[str, Any] = {}
    config_files: dict[str, str] = {}
    ragdiff_version: str
    filters: list[str] = []
    judge_model: str | None = None
    prompt_versions: dict[str, str] = {}
    duration_s: float | None = None
    redactions: dict[str, int] = {}  # names and counts, never values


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

    def results_by_check(self) -> dict[str, list[tuple[str, CheckResult]]]:
        """Return (case id, result) pairs for each check, in the order the checks ran."""
        found: dict[str, list[tuple[str, CheckResult]]] = {}
        for record in self.results:
            for check in record.checks:
                found.setdefault(check.name, []).append((record.case_id, check))
        return found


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

    def start(self, info: RunInfo, *, overwrite: bool = False) -> "RunWriter":
        """Begin a run in a hidden `.incomplete-` folder, which stays if the run is cut off."""
        self.check_tag(info.tag, overwrite=overwrite)
        try:
            self.runs.mkdir(parents=True, exist_ok=True)
            folder, run_id = self._new_folder(info)
            meta = RunMeta(**info.model_dump(), run_id=run_id)
            (folder / _META).write_bytes(_to_json(meta, indent=2) + b"\n")
            for name in (_RESPONSES, _RESULTS):
                (folder / name).touch()
        except OSError as error:
            raise StoreError(f"cannot save run: {error.strerror}") from error
        return RunWriter(self, meta, folder)

    def list_runs(self) -> list[RunMeta]:
        """Return every complete run, oldest first."""
        metas = [
            _read_meta(path)
            for path in self.runs.glob(f"*/{_META}")
            if not path.parent.name.startswith(_INCOMPLETE)
        ]
        return sorted(metas, key=lambda meta: (meta.created_at, meta.run_id))

    def count_cases(self, meta: RunMeta) -> int:
        """Return how many cases a run has, without parsing them."""
        lines = _read(self.runs / meta.run_id / _RESPONSES).split(b"\n")
        return sum(bool(line.strip()) for line in lines)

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

    def _new_folder(self, info: RunInfo) -> tuple[Path, str]:
        """Create a folder and return it with the run id. Adds -2, -3, … if the id is taken."""
        name = f"{info.created_at.astimezone(UTC):%Y%m%dT%H%M%SZ}-{info.tag}"
        for number in itertools.count(1):
            run_id = name if number == 1 else f"{name}-{number}"
            folder = self.runs / f"{_INCOMPLETE}{run_id}"
            if (self.runs / run_id).exists():
                continue
            with suppress(FileExistsError):
                folder.mkdir()
                return folder, run_id
        raise AssertionError("unreachable")

    def _delete(self, meta: RunMeta) -> None:
        folder = self.runs / meta.run_id
        # If a file is in use, the newer run still wins because `load` takes the latest.
        with suppress(OSError):
            (folder / _META).unlink()
            shutil.rmtree(folder)


class RunWriter:
    """Writes one run. Cases are on disk as soon as they are added."""

    def __init__(self, store: RunStore, meta: RunMeta, folder: Path) -> None:
        self.meta = meta
        self.folder = folder
        self._store = store
        self._responses: list[ResponseRecord] = []
        self._results: list[ResultRecord] = []

    def add(self, response: ResponseRecord, result: ResultRecord) -> None:
        """Append one finished case."""
        self._responses.append(response)
        self._results.append(result)
        try:
            for name, record in ((_RESPONSES, response), (_RESULTS, result)):
                with (self.folder / name).open("ab") as file:
                    file.write(_to_lines([record]))
        except OSError as error:
            raise self._failure(error) from error

    def finish(
        self,
        order: Iterable[str],
        duration_s: float | None = None,
        redactions: Mapping[str, int] | None = None,
    ) -> Run:
        """Sort the cases into `order`, then make the run visible in one step.

        Earlier runs with the same tag are deleted only after that.
        """
        position = {case_id: index for index, case_id in enumerate(order)}
        self._responses.sort(key=lambda record: position[record.case_id])
        self._results.sort(key=lambda record: position[record.case_id])
        extra = {"duration_s": duration_s, "redactions": dict(redactions or {})}
        self.meta = self.meta.model_copy(update=extra)
        replaced = self._store._tagged(self.meta.tag)
        try:
            _replace_file(self.folder / _RESPONSES, _to_lines(self._responses))
            _replace_file(self.folder / _RESULTS, _to_lines(self._results))
            _replace_file(self.folder / _META, _to_json(self.meta, indent=2) + b"\n")
            finished = self._store.runs / self.meta.run_id
            _rename(self.folder, finished)
            self.folder = finished
        except OSError as error:
            raise self._failure(error) from error
        for old in replaced:
            self._store._delete(old)
        return Run(self.meta, self._responses, self._results)

    def _failure(self, error: OSError) -> StoreError:
        return StoreError(
            f"cannot save run: {error.strerror}; what was saved so far is in {self.folder}"
        )


def _replace_file(path: Path, content: bytes) -> None:
    """Never leaves a half-written file behind."""
    unfinished = path.with_name(f"{path.name}.tmp")
    unfinished.write_bytes(content)
    unfinished.replace(path)


def _rename(source: Path, target: Path) -> None:
    # On Windows a virus scanner or indexer can hold new files open for a moment.
    for delay in (0.1, 0.3, 1.0):
        try:
            source.rename(target)
            return
        except PermissionError:
            time.sleep(delay)
    source.rename(target)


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
