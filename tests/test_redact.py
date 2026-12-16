from typing import Any

import pytest

from ragdiff.config import Config
from ragdiff.redact import Redactor

LONG = "s3cr3t-value-123"


def redactor(environ: dict[str, str], **config: Any) -> Redactor:
    target = {"type": "http", "url": "http://rag.test", "headers": config.pop("headers", {})}
    return Redactor(
        Config.model_validate({"dataset": "d.jsonl", "target": target, **config}), environ
    )


@pytest.mark.parametrize(
    "name", ["OPENAI_API_KEY", "hf_token", "MY_SECRET_2", "DB_PASSWORD", "monkeys"]
)
def test_secret_looking_environment_variables_are_redacted_everywhere(name: str) -> None:
    redact = redactor({name: LONG})
    assert redact.error(f"bad {LONG}!") == "bad ***!"
    assert redact.data({"a": [LONG, 1, None], LONG: f"x{LONG}"}) == {
        "a": ["***", 1, None],
        "***": "x***",
    }


def test_other_and_short_environment_variables_are_left_alone() -> None:
    redact = redactor({"HOME": "/home/someone", "SORT_KEY": "chapter", "A_TOKEN": ""})
    assert redact.error("/home/someone chapter") == "/home/someone chapter"


def test_variables_in_the_config_are_redacted_at_any_length_in_errors_only() -> None:
    redact = redactor({"PIN": "pin42"}, headers={"X-Id": "v-${PIN}"})
    assert redact.error("got v-pin42") == "got v-***"
    assert redact.data("got v-pin42") == "got v-pin42"


def test_variables_outside_the_headers_count_as_referenced() -> None:
    redact = redactor({"JUDGE": LONG}, judge={"api_key": "${JUDGE}"})
    assert redact.data(LONG) == "***"


@pytest.mark.parametrize(
    "name", ["Authorization", "cookie", "X-API-Key", "X-Auth", "my-token", "Secret", "X-Password"]
)
def test_static_values_of_secret_headers_are_redacted(name: str) -> None:
    redact = redactor({}, headers={name: "pin42"})
    assert redact.error("got pin42") == "got ***"


@pytest.mark.parametrize("name", ["Accept", "Content-Type", "X-Version", "User-Agent"])
def test_static_values_of_other_headers_stay_readable(name: str) -> None:
    redact = redactor({}, headers={name: "application/json"})
    assert redact.error("expected application/json") == "expected application/json"


def test_parts_of_static_secret_headers_are_redacted() -> None:
    redact = redactor(
        {}, headers={"Authorization": f"Bearer {LONG}", "Cookie": "a=1; sid=abcdefgh1"}
    )
    assert redact.error(f"Bearer token {LONG} sid abcdefgh1") == "Bearer token *** sid ***"


def test_variables_set_later_are_redacted() -> None:
    # A Python target may load a .env file when it is imported.
    environ: dict[str, str] = {}
    redact = redactor(environ)
    environ["LATE_KEY"] = LONG
    assert redact.data(LONG) == "***"


def test_longer_values_are_replaced_first() -> None:
    redact = redactor({"A_KEY": "abcdefgh", "B_KEY": "abcdefgh-extra"})
    assert redact.error("abcdefgh-extra") == "***"


def test_surrounding_whitespace_in_a_value_is_ignored() -> None:
    assert redactor({"A_KEY": f"{LONG}\n"}).error(f"<{LONG}>") == "<***>"


def test_unset_variable_is_ignored() -> None:
    assert redactor({}, headers={"Authorization": "${NOPE}"}).error("text") == "text"


def test_repr_does_not_show_values() -> None:
    assert LONG not in repr(redactor({"A_KEY": LONG}))
