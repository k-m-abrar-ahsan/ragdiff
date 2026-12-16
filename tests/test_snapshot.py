import json
from pathlib import Path
from typing import Any

import pytest

from ragdiff.config import load_config
from ragdiff.lang.wordlists import LanguageFileError
from ragdiff.snapshot import config_snapshot, file_hashes, snapshot_hash

BASE = "dataset: data/d.jsonl\ntarget: {type: http, url: 'http://rag.test/ask'}\n"


def snapshot(folder: Path, text: str) -> dict[str, Any]:
    folder.mkdir(exist_ok=True)
    path = folder / "ragdiff.yaml"
    path.write_text(text, encoding="utf-8")
    return config_snapshot(load_config(path), folder)


def test_formatting_comments_order_and_folder_do_not_matter(tmp_path: Path) -> None:
    first = snapshot(tmp_path / "a", BASE + "concurrency: 4\n")
    second = snapshot(
        tmp_path / "b",
        "# comment\ntarget:\n    url: http://rag.test/ask\n    type: http\n\n"
        "dataset: 'data/d.jsonl'\n",
    )
    assert first == second
    assert snapshot_hash(first, {}) == snapshot_hash(second, {})
    assert tmp_path.name not in json.dumps(first)


def test_a_changed_setting_changes_the_hash(tmp_path: Path) -> None:
    first = snapshot(tmp_path, BASE)
    second = snapshot(tmp_path, BASE + "checks: {retrieval: {k: 3}}\n")
    assert snapshot_hash(first, {}) != snapshot_hash(second, {})
    assert second["checks"]["retrieval"]["k"] == 3


def test_paths_are_relative_to_the_config(tmp_path: Path) -> None:
    text = BASE.replace("data/d", "../d") + "languages: {bn: {boilerplate: {extra: lang/b.txt}}}\n"
    data = snapshot(tmp_path, text)
    assert data["dataset"] == "../d.jsonl"
    assert data["languages"]["bn"]["boilerplate"]["extra"] == "lang/b.txt"


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        ("headers: {Authorization: 'Bearer ${K}'}", {"Authorization": "Bearer ${K}"}),
        ("headers: {Authorization: Bearer abc}", {"Authorization": "***"}),
        ("headers: {Accept: text/plain}", {"Accept": "text/plain"}),
    ],
)
def test_headers(tmp_path: Path, target: str, expected: dict[str, str]) -> None:
    text = f"dataset: d\ntarget:\n  type: http\n  url: http://rag.test\n  {target}\n"
    assert snapshot(tmp_path, text)["target"]["headers"] == expected


def test_secrets_typed_elsewhere_are_hidden(tmp_path: Path) -> None:
    data = snapshot(
        tmp_path,
        """
        dataset: d.jsonl
        target:
          type: http
          url: http://me:pw123@rag.test:80/ask?v=1&api_key=pw123#x
          body: {q: "{question}", opts: [{token: pw123, max_tokens: 5, key: "{question}"}]}
        judge: {api_key: pw123, endpoint: "https://me:pw123@judge.test/v1"}
        """,
    )
    assert "pw123" not in json.dumps(data)
    assert data["target"]["url"] == "http://***@rag.test:80/ask?v=1&api_key=***#x"
    assert data["target"]["body"] == {
        "q": "{question}",
        "opts": [{"token": "***", "max_tokens": 5, "key": "{question}"}],
    }


def test_unusual_yaml_values_in_the_body(tmp_path: Path) -> None:
    text = (
        "dataset: d\ntarget: {type: http, url: 'http://a', body: {x: {1: 2026-01-01, b: null}}}\n"
    )
    assert snapshot(tmp_path, text)["target"]["body"] == {"x": {"1": "2026-01-01", "b": None}}


LANGUAGES = """languages:
  bn:
    abbreviations: {extra: lang/a.txt}
    refusal_patterns: {extra: lang/r.txt}
    boilerplate: {extra: lang/b.txt}
  en: {boilerplate: {extra: lang/b.txt}}
"""


def test_each_referenced_file_is_hashed_by_content(tmp_path: Path) -> None:
    (tmp_path / "lang").mkdir()
    for name in "arb":
        (tmp_path / "lang" / f"{name}.txt").write_bytes(name.encode() + b"\nx\n")
    path = tmp_path / "ragdiff.yaml"
    path.write_text(BASE + LANGUAGES)
    config = load_config(path)
    first = file_hashes(config, tmp_path)
    assert list(first) == ["lang/a.txt", "lang/b.txt", "lang/r.txt"]

    (tmp_path / "lang" / "a.txt").write_bytes(b"\xef\xbb\xbfa\r\nx\r\n")
    assert file_hashes(config, tmp_path) == first

    (tmp_path / "lang" / "r.txt").write_bytes(b"changed")
    second = file_hashes(config, tmp_path)
    assert {name for name in first if first[name] != second[name]} == {"lang/r.txt"}
    data = config_snapshot(config, tmp_path)
    assert snapshot_hash(data, first) != snapshot_hash(data, second)

    (tmp_path / "lang" / "b.txt").unlink()
    with pytest.raises(LanguageFileError, match=r"b\.txt: cannot read file"):
        file_hashes(config, tmp_path)
