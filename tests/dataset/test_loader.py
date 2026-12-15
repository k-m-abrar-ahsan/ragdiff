import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from ragdiff.dataset.loader import DatasetError, filter_by_tags, load_dataset
from ragdiff.dataset.schema import CaseType, GoldenCase

EXAMPLES = Path(__file__).parents[2] / "datasets" / "examples"


def line(case_id: str = "c1", **fields: Any) -> str:
    return json.dumps({"id": case_id, "question": "কেন?", **fields}, ensure_ascii=False)


@pytest.fixture
def dataset_file(tmp_path: Path) -> Path:
    return tmp_path / "golden.jsonl"


def errors_for(path: Path, content: bytes) -> list[str]:
    path.write_bytes(content)
    with pytest.raises(DatasetError) as error:
        load_dataset(path)
    return str(error.value).splitlines()


def test_loads_cases_in_order_and_skips_blank_lines(dataset_file: Path) -> None:
    dataset_file.write_bytes(f"{line('a')}\n\n  \n{line('b')}\n".encode())
    dataset = load_dataset(dataset_file)
    assert [case.id for case in dataset.cases] == ["a", "b"]
    assert dataset.cases[0].question == "কেন?"
    assert dataset.warnings == []


def test_default_lang_only_fills_missing_lang(dataset_file: Path) -> None:
    dataset_file.write_bytes(f"{line('a')}\n{line('b', lang='en')}".encode())
    dataset = load_dataset(dataset_file, default_lang="bn")
    assert [case.lang for case in dataset.cases] == ["bn", "en"]


def test_hash_ignores_bom_and_crlf_but_not_content(dataset_file: Path) -> None:
    text = f"{line('a')}\n{line('b')}\n".encode()
    hashes = []
    for content in (
        text,
        b"\xef\xbb\xbf" + text,
        text.replace(b"\n", b"\r\n"),
        text.replace(b'"b"', b'"z"'),
    ):
        dataset_file.write_bytes(content)
        hashes.append(load_dataset(dataset_file).hash)
    assert hashes[:3] == [hashlib.sha256(text).hexdigest()] * 3
    assert hashes[3] != hashes[0]


def test_unicode_line_separator_inside_a_string(dataset_file: Path) -> None:
    dataset_file.write_bytes(line(expected_answer="one\u2028two").encode())
    assert load_dataset(dataset_file).cases[0].expected_answer == "one\u2028two"


def test_every_bad_line_is_reported(dataset_file: Path) -> None:
    content = "\n".join([line("ok"), "{oops", line("bad", type="maybe"), "[1]", '{"id": "x"}'])
    errors = errors_for(dataset_file, content.encode())
    assert [e.removeprefix(str(dataset_file)).split(" ")[0] for e in errors] == [
        ":2:",
        ":3:",
        ":4:",
        ":5:",
    ]
    assert "invalid JSON" in errors[0]
    assert "case 'bad': type:" in errors[1]
    assert "expected a JSON object" in errors[2]
    assert "case 'x': question:" in errors[3]


def test_duplicate_id_names_both_lines(dataset_file: Path) -> None:
    errors = errors_for(dataset_file, f"{line('a')}\n{line('b')}\n{line('a')}".encode())
    assert errors == [f"{dataset_file}:3: case 'a': duplicate id, first used on line 1"]


def test_invalid_utf8(dataset_file: Path) -> None:
    assert errors_for(dataset_file, b'{"id": "\xff"}') == [f"{dataset_file}:1: not valid UTF-8"]


@pytest.mark.parametrize("content", [b"", b"\n \n"])
def test_empty_dataset_is_an_error(dataset_file: Path, content: bytes) -> None:
    assert errors_for(dataset_file, content) == [f"{dataset_file}: dataset has no cases"]


def test_missing_file(dataset_file: Path) -> None:
    with pytest.raises(DatasetError, match="cannot read dataset"):
        load_dataset(dataset_file)


def test_warnings_name_line_and_case(dataset_file: Path) -> None:
    dataset_file.write_bytes(f"\n{line('a', note='hi')}".encode())
    assert load_dataset(dataset_file).warnings == [
        f"{dataset_file}:2: case 'a': unknown field 'note'"
    ]


@pytest.mark.parametrize(
    ("tags", "expected"),
    [([], ["a", "b", "c"]), (["x"], ["a", "b"]), (["y", "z"], ["b"]), (["nope"], [])],
)
def test_filter_by_tags_matches_any(tags: list[str], expected: list[str]) -> None:
    cases = [
        GoldenCase(id="a", question="?", tags=["x"]),
        GoldenCase(id="b", question="?", tags=["x", "y"]),
        GoldenCase(id="c", question="?"),
    ]
    assert [case.id for case in filter_by_tags(cases, tags)] == expected


@pytest.mark.parametrize("name", ["tiny_en.jsonl", "tiny_bn.jsonl"])
def test_examples_load_cleanly_and_cover_every_type(name: str) -> None:
    dataset = load_dataset(EXAMPLES / name)
    assert dataset.warnings == []
    assert {case.type for case in dataset.cases} == set(CaseType)


def test_bangla_example_links_languages_by_pair_id() -> None:
    cases = load_dataset(EXAMPLES / "tiny_bn.jsonl").cases
    assert {c.lang for c in cases if c.pair_id == "borrow-limit"} == {"bn", "en", "bn-latn"}
