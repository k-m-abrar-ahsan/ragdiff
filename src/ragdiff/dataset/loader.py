"""Load golden datasets from JSONL files."""

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from ragdiff.dataset.schema import GoldenCase

_BOM = b"\xef\xbb\xbf"


class DatasetError(Exception):
    """The dataset can't be used. The message lists every problem found."""


@dataclass(frozen=True)
class Dataset:
    """A validated golden dataset."""

    path: Path
    cases: list[GoldenCase]
    hash: str
    warnings: list[str]


def load_dataset(path: Path, default_lang: str = "en") -> Dataset:
    """Read and validate a JSONL dataset.

    Cases without a `lang` get `default_lang`. Blank lines are ignored.
    Raises `DatasetError` listing every invalid line, not just the first.
    """
    try:
        content = canonical_bytes(path.read_bytes())
    except OSError as error:
        raise DatasetError(f"{path}: cannot read dataset: {error.strerror}") from error

    cases: list[GoldenCase] = []
    errors: list[str] = []
    warnings: list[str] = []
    first_line: dict[str, int] = {}

    # Split on LF only: str.splitlines() would also break on characters such as
    # U+2028, which are legal inside JSON strings.
    for number, raw in enumerate(content.split(b"\n"), start=1):
        if not raw.strip():
            continue
        where = f"{path}:{number}"
        try:
            data = _parse_object(raw)
        except ValueError as error:
            errors.append(f"{where}: {error}")
            continue

        if isinstance(data.get("id"), str):
            where += f": case '{data['id']}'"
        try:
            case = GoldenCase.model_validate({"lang": default_lang, **data})
        except ValidationError as error:
            errors.extend(f"{where}: {problem}" for problem in _describe(error))
            continue

        if case.id in first_line:
            errors.append(f"{where}: duplicate id, first used on line {first_line[case.id]}")
            continue
        first_line[case.id] = number
        cases.append(case)
        warnings.extend(f"{where}: {message}" for message in case.warnings())

    if not cases and not errors:
        errors.append(f"{path}: dataset has no cases")
    if errors:
        raise DatasetError("\n".join(errors))
    return Dataset(path, cases, hashlib.sha256(content).hexdigest(), warnings)


def filter_by_tags(cases: Iterable[GoldenCase], tags: Iterable[str]) -> list[GoldenCase]:
    """Return the cases that have at least one of `tags`, or all cases if `tags` is empty."""
    wanted = set(tags)
    return [case for case in cases if not wanted or wanted.intersection(case.tags)]


def canonical_bytes(content: bytes) -> bytes:
    """Drop a BOM and CRLFs so the hash doesn't depend on the editor or OS (PRD D1)."""
    return content.removeprefix(_BOM).replace(b"\r\n", b"\n")


def _parse_object(raw: bytes) -> dict[str, Any]:
    try:
        data = json.loads(raw.decode("utf-8"))
    except UnicodeDecodeError as error:
        raise ValueError("not valid UTF-8") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid JSON: {error.msg} (column {error.colno})") from error
    if not isinstance(data, dict):
        raise ValueError("expected a JSON object")
    return data


def _describe(error: ValidationError) -> list[str]:
    return [
        f"{'.'.join(map(str, item['loc']))}: {item['msg'].removeprefix('Value error, ')}"
        for item in error.errors()
    ]
