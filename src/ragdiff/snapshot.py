"""The config as stored with a run, so two runs can be compared (PRD D83)."""

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from ragdiff.config import SECRET_HEADER, SECRET_NAME, Config
from ragdiff.dataset.loader import canonical_bytes
from ragdiff.lang.wordlists import LanguageFileError

_HIDDEN = "***"
_USERINFO = re.compile(r"(?<=://)[^/?#]*@")
_QUERY_VALUE = re.compile(r"(?<=[?&])([^=&#]*)=([^&#]*)")


def config_snapshot(config: Config, folder: Path) -> dict[str, Any]:
    """Return every setting, defaults included, as JSON data with sorted keys.

    `${NAME}` stays as written. Secrets typed directly into the config become `***`. Paths
    are relative to `folder`, the config file's folder, so they are the same on every machine.
    """
    data = _plain(config.model_dump(), folder)
    target = data["target"]
    if "url" in target:
        target["url"] = _hide_in_url(target["url"])
    for name, value in target.get("headers", {}).items():
        if SECRET_HEADER.search(name):
            target["headers"][name] = _hide(value)
    if "body" in target:
        target["body"] = _hide_by_name(target["body"])
    judge = data["judge"]
    judge["endpoint"] = _hide_in_url(judge["endpoint"])
    if judge["api_key"]:
        judge["api_key"] = _hide(judge["api_key"])
    snapshot: dict[str, Any] = json.loads(_canonical(data))
    return snapshot


def file_hashes(config: Config, folder: Path) -> dict[str, str]:
    """Return the hash of every file the config refers to, by its path in the snapshot.

    Line endings and a BOM don't matter (D1). The dataset has its own hash. Raises
    `LanguageFileError` if a file can't be read.
    """
    hashes = {}
    for language in config.languages.values():
        for words in (language.abbreviations, language.refusal_patterns, language.boilerplate):
            if words.extra is None:
                continue
            try:
                content = canonical_bytes(words.extra.read_bytes())
            except OSError as error:
                raise LanguageFileError(
                    f"{words.extra}: cannot read file: {error.strerror}"
                ) from error
            hashes[_plain(words.extra, folder)] = hashlib.sha256(content).hexdigest()
    return dict(sorted(hashes.items()))


def snapshot_hash(snapshot: dict[str, Any], files: dict[str, str]) -> str:
    """Return a hash of the settings and the contents of the files they refer to.

    Comments, formatting and key order in the config file don't change it.
    """
    data = {"config": snapshot, "files": files}
    return hashlib.sha256(_canonical(data).encode("utf-8")).hexdigest()


def _canonical(data: dict[str, Any]) -> str:
    return json.dumps(data, sort_keys=True, ensure_ascii=False)


def _plain(value: Any, folder: Path) -> Any:
    if isinstance(value, dict):
        # YAML allows keys such as 1 and dates, which can't be sorted with text.
        return {str(key): _plain(item, folder) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(item, folder) for item in value]
    if isinstance(value, Path):
        inside = value.is_relative_to(folder)
        return (value.relative_to(folder) if inside else value).as_posix()
    if value is None or isinstance(value, bool | int | float | str):
        return value
    return str(value)


def _hide(value: str) -> str:
    """Hide a secret that was typed in. A value with `${NAME}` or {question} isn't one."""
    return value if "${" in value or "{question}" in value or "{lang}" in value else _HIDDEN


def _hide_by_name(data: Any) -> Any:
    if isinstance(data, list):
        return [_hide_by_name(item) for item in data]
    if isinstance(data, dict):
        return {
            name: _hide(value)
            if isinstance(value, str) and SECRET_NAME.search(name)
            else _hide_by_name(value)
            for name, value in data.items()
        }
    return data


def _hide_in_url(url: str) -> str:
    def hide(match: re.Match[str]) -> str:
        secret = SECRET_NAME.search(match[1])
        return f"{match[1]}={_HIDDEN if secret else match[2]}"

    return _QUERY_VALUE.sub(hide, _USERINFO.sub(f"{_HIDDEN}@", url))
