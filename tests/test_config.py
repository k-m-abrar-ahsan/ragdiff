import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from ragdiff.config import (
    Config,
    ConfigError,
    HttpTarget,
    PythonTarget,
    expand_headers,
    expand_secret,
    load_config,
    typed_secret_warnings,
)

ROOT = Path(__file__).parents[1]
MINIMAL: dict[str, Any] = {
    "dataset": "golden.jsonl",
    "target": {"type": "http", "url": "http://localhost:8000/ask"},
}


@pytest.fixture
def config_file(tmp_path: Path) -> Path:
    return tmp_path / "ragdiff.yaml"


def load(path: Path, data: object) -> Config:
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return load_config(path)


def errors_for(path: Path, data: object) -> list[str]:
    with pytest.raises(ConfigError) as error:
        load(path, data)
    return [line.removeprefix(f"{path}: ") for line in str(error.value).splitlines()]


def with_target(**fields: object) -> dict[str, Any]:
    return {**MINIMAL, "target": {**MINIMAL["target"], **fields}}


# The documented examples


def test_example_file_shows_the_defaults() -> None:
    example = load_config(ROOT / "ragdiff.example.yaml")
    assert isinstance(example.target, HttpTarget)
    minimal = Config.model_validate(
        {
            "dataset": example.dataset,
            "target": {"type": "http", "url": example.target.url},
            "languages": {"bn": {"refusal_patterns": {"also_match": ["en"]}}},
            "judge": {},
        }
    )
    assert example == minimal


def test_commented_examples_in_the_example_file_are_valid(config_file: Path) -> None:
    text = (ROOT / "ragdiff.example.yaml").read_text(encoding="utf-8")
    # Uncomment every "# key: value" example except the alternative python target.
    head, rest = text.split("# Example: call a Python function instead.\n")
    python_target, tail = rest.split("\n\n", 1)
    example = re.compile(r"^  # ((?!Example) *[\w-]+:.*)$", re.MULTILINE)
    config_file.write_text(example.sub(r"  \1", head) + tail, encoding="utf-8")
    target = load_config(config_file).target
    assert isinstance(target, HttpTarget)
    assert target.headers == {"Authorization": "Bearer ${RAG_API_KEY}"}
    assert target.response_map.contexts_item.id == "doc_id"
    assert target.response_map.citations_item.quote == "excerpt"

    config_file.write_text(
        "dataset: d.jsonl\n" + re.sub(r"^# ", "", python_target, flags=re.M), encoding="utf-8"
    )
    assert isinstance(load_config(config_file).target, PythonTarget)


def test_prd_example_is_valid(config_file: Path) -> None:
    prd = (ROOT / "PRD.md").read_text(encoding="utf-8")
    block = prd.split("### 6.4 Config")[1].split("```yaml\n")[1].split("```")[0]
    config_file.write_text(block, encoding="utf-8")
    load_config(config_file)


# Values


def test_minimal_config_defaults(config_file: Path) -> None:
    config = load(config_file, MINIMAL)
    assert isinstance(config.target, HttpTarget)
    assert config.target.body == {"question": "{question}"}
    assert config.target.response_map.contexts == "contexts"
    assert (config.default_lang, config.concurrency, config.checks.retrieval.k) == ("en", 4, 5)
    assert config.languages == {}
    assert not config.judge.enabled
    assert config.compare.seed == 42


def test_paths_are_relative_to_the_config_file(config_file: Path) -> None:
    language = {"refusal_patterns": {"extra": "lang/bn.txt"}}
    config = load(config_file, {**MINIMAL, "languages": {"bn": language}})
    assert config.dataset == config_file.parent / "golden.jsonl"
    assert config.languages["bn"].refusal_patterns.extra == config_file.parent / "lang/bn.txt"


def test_python_target(config_file: Path) -> None:
    target = {"type": "python", "callable": "mypkg.rag:answer"}
    assert load(config_file, {**MINIMAL, "target": target}).target == PythonTarget(
        type="python", callable="mypkg.rag:answer"
    )


# Errors


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({"datset": "x"}, "datset: unknown key"),
        ({"checks": {"retrieval": {"k": 0}}}, "checks.retrieval.k: "),
        ({"checks": {"citation": {"treshold": 90}}}, "checks.citation.treshold: unknown key"),
        ({"checks": {"citation": {"threshold": 101}}}, "checks.citation.threshold: "),
        ({"checks": {"citation": {"method": "close"}}}, "checks.citation.method: "),
        ({"concurrency": 0}, "concurrency: "),
        ({"default_lang": "not a code"}, "default_lang: "),
        ({"compare": {"alpha": 1}}, "compare.alpha: "),
        ({"judge": {"metrics": ["vibes"]}}, "judge.metrics.0: "),
        ({"languages": {"bn": {"normalize": ["nukat"]}}}, "languages.bn.normalize.0: "),
        ({"languages": {"bn": {"sentence_split": "."}}}, "languages.bn.sentence_split: unknown"),
        ({"languages": {"bn": {"refusal_patterns": "builtin"}}}, "languages.bn.refusal_patterns: "),
        ({"languages": {"en": {"normalize": ["nfc"]}}}, "languages: 'normalize' only applies to"),
        ({"target": {"type": "grpc"}}, "target: "),
        ({"target": {"type": "http"}}, "target.url: "),
        ({"target": {"type": "http", "url": "localhost:8000"}}, "target.url: "),
        ({"target": {"type": "python", "callable": "mypkg.rag"}}, "target.callable: "),
        ({"target": {"type": "python", "callable": "a:b", "url": "x"}}, "target.url: unknown key"),
    ],
)
def test_error_names_the_key(config_file: Path, change: dict[str, Any], expected: str) -> None:
    errors = errors_for(config_file, {**MINIMAL, **change})
    assert len(errors) == 1
    assert errors[0].startswith(expected)


def test_every_error_is_reported(config_file: Path) -> None:
    errors = errors_for(config_file, {"target": MINIMAL["target"], "concurrency": 0, "x": 1})
    assert [e.split(":")[0] for e in errors] == ["dataset", "concurrency", "x"]


@pytest.mark.parametrize("data", [None, [], "text"])
def test_config_must_be_a_mapping(config_file: Path, data: object) -> None:
    assert errors_for(config_file, data) == ["expected a mapping of settings"]


def test_invalid_yaml_names_the_line(config_file: Path) -> None:
    config_file.write_text("dataset: a\ntarget: [\n", encoding="utf-8")
    with pytest.raises(ConfigError, match=r"ragdiff\.yaml: invalid YAML.*line 3"):
        load_config(config_file)


def test_missing_file(config_file: Path) -> None:
    with pytest.raises(ConfigError, match=r"cannot read config"):
        load_config(config_file)


# Headers and secrets (D27)

SECRET = "s3cr3t-value"
TEMPLATE = {"Authorization": "Bearer ${RAG_KEY}", "X-Plain": "a $5 b"}


def test_headers_are_expanded_on_request(config_file: Path) -> None:
    config = load(config_file, with_target(headers=TEMPLATE))
    assert isinstance(config.target, HttpTarget)
    expanded = expand_headers(config.target.headers, {"RAG_KEY": SECRET})
    assert {k: v.get_secret_value() for k, v in expanded.items()} == {
        "Authorization": f"Bearer {SECRET}",
        "X-Plain": "a $5 b",
    }


def test_loaded_config_and_expanded_headers_never_show_the_secret(
    config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_KEY", SECRET)
    config = load(config_file, with_target(headers=TEMPLATE))
    assert isinstance(config.target, HttpTarget)
    expanded = expand_headers(config.target.headers, {"RAG_KEY": SECRET})
    assert SECRET not in config.model_dump_json() + repr(config) + repr(expanded) + str(expanded)


def test_unset_variable_is_a_clear_error_without_other_secrets() -> None:
    headers = {"A": "${RAG_KEY}", "B": "${RAG_KEY} ${MISSING}"}
    with pytest.raises(ConfigError) as error:
        expand_headers(headers, {"RAG_KEY": SECRET})
    message = "target.headers.B: environment variable MISSING is not set"
    assert str(error.value) == message


def test_judge_api_key_is_protected_like_headers(
    config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("JUDGE_KEY", SECRET)
    config = load(config_file, {**MINIMAL, "judge": {"api_key": "${JUDGE_KEY}"}})
    assert config.judge.api_key == "${JUDGE_KEY}"
    key = expand_secret("judge.api_key", config.judge.api_key, {"JUDGE_KEY": SECRET})
    assert key.get_secret_value() == SECRET
    assert SECRET not in config.model_dump_json() + repr(config) + repr(key) + str(key)


def test_unset_judge_api_key_is_a_clear_error() -> None:
    with pytest.raises(ConfigError) as error:
        expand_secret("judge.api_key", "${JUDGE_KEY}", {})
    assert str(error.value) == "judge.api_key: environment variable JUDGE_KEY is not set"


def test_malformed_judge_api_key_reference(config_file: Path) -> None:
    errors = errors_for(config_file, {**MINIMAL, "judge": {"api_key": "${JUDGE KEY}"}})
    assert len(errors) == 1
    assert errors[0].startswith("judge.api_key: ")


def test_old_api_key_env_is_rejected(config_file: Path) -> None:
    errors = errors_for(config_file, {**MINIMAL, "judge": {"api_key_env": "JUDGE_KEY"}})
    assert errors == ["judge.api_key_env: unknown key"]


@pytest.mark.parametrize("value", ["${}", "${1X}", "${A B}", "${OPEN"])
def test_malformed_variable_reference(config_file: Path, value: str) -> None:
    errors = errors_for(config_file, with_target(headers={"A": value}))
    assert len(errors) == 1
    assert errors[0].startswith("target.headers.A: ")


@pytest.mark.parametrize(
    ("setting", "fields"),
    [
        ("target.headers.Authorization", {"headers": {"Authorization": "Bearer abc"}}),
        ("target.headers.x-api-key", {"headers": {"x-api-key": "abc"}}),
        ("judge.api_key", {"judge": {"api_key": "abc"}}),
        (None, {"headers": {"Authorization": "Bearer ${K}", "Accept": "a"}}),
        (None, {"judge": {"api_key": "${K}"}}),
    ],
)
def test_typed_secrets_are_warned_about(setting: str | None, fields: dict[str, Any]) -> None:
    target = {"type": "http", "url": "http://a", "headers": fields.pop("headers", {})}
    config = Config.model_validate({"dataset": "d", "target": target, **fields})
    warnings = typed_secret_warnings(config)
    if setting is None:
        assert warnings == []
    else:
        assert warnings == [
            f"{setting} has a secret typed into the config file; "
            "use ${NAME} instead and set NAME in the environment"
        ]
