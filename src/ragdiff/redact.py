"""Keep secrets out of stored results and messages (PRD D69, D70, D78, D84)."""

import html
import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from typing import Any
from urllib.parse import quote

from ragdiff.config import (
    SECRET_HEADER,
    SECRET_NAME,
    Config,
    HttpTarget,
    expand_secret,
    referenced_variables,
    secret_settings,
)

_REDACTED = "***"
# Shorter values are unlikely to be secrets, and removing them could damage real answers.
_MIN_LENGTH = 8
_HEADER_PARTS = re.compile(r"[\s;,=]+")

# What to remove, and the variables or settings it came from. Longest first, so that no
# part of a longer value is left.
_Secrets = dict[str, set[str]]


class Redactor:
    """Replaces secret values with `***` and counts replacements in responses.

    The environment is read on every call, because a Python target may load more variables
    when it is imported.
    """

    def __init__(self, config: Config, environ: Mapping[str, str]) -> None:
        self._environ = environ
        self._referenced = referenced_variables(config.model_dump_json())
        self._ignored = {name.lower() for name in config.redaction.ignore_env}
        self._required = secret_settings(config.target, config.judge)
        headers = config.target.headers if isinstance(config.target, HttpTarget) else {}
        self._headers = {
            name: template for name, template in headers.items() if SECRET_HEADER.search(name)
        }
        self._counts: Counter[str] = Counter()

    def error(self, text: str) -> str:
        """Redact a message. Also removes short secrets that the config refers to."""
        return _replace(text, self._secrets(min_length=1), Counter())

    def data(self, data: Any) -> Any:
        """Redact every string in JSON data. Values under 8 characters are left alone."""
        return _replace_all(data, self._secrets(_MIN_LENGTH), Counter())

    def response(self, data: Any) -> Any:
        """Redact like `data`, and count what was removed for `warnings`."""
        return _replace_all(data, self._secrets(_MIN_LENGTH), self._counts)

    def warnings(self) -> list[str]:
        """Say which variables were redacted in responses, since that can change scores."""
        lines = []
        for name, count in sorted(self._counts.items(), key=lambda item: (-item[1], item[0])):
            times = "once" if count == 1 else f"{count} times"
            line = f"{name}'s value was redacted {times} in the target's responses"
            if name in self._environ and name not in self._required:
                line += " (not a secret? add it to redaction.ignore_env)"
            lines.append(line)
        return lines

    def _secrets(self, min_length: int) -> _Secrets:
        values: _Secrets = {}

        def add(value: str, sources: Iterable[str], at_least: int) -> None:
            value = value.strip()
            if len(value) >= at_least:
                values.setdefault(value, set()).update(sources)

        for name, value in self._environ.items():
            if name.lower() in self._ignored:
                continue
            if SECRET_NAME.search(name):
                add(value, [name], _MIN_LENGTH)
            if name in self._referenced:
                add(value, [name], min_length)
        for name, template in self._headers.items():
            variables = referenced_variables(template)
            if variables <= self._environ.keys():
                value = expand_secret(name, template, self._environ).get_secret_value()
                sources = variables or {f"target.headers.{name}"}
                add(value, sources, min_length)
                # "Bearer abc": the target may repeat only the token.
                for part in _HEADER_PARTS.split(value):
                    add(part, sources, _MIN_LENGTH)

        forms: _Secrets = {}
        for value, found in values.items():
            for form in _forms(value):
                forms.setdefault(form, set()).update(found)
        return dict(sorted(forms.items(), key=lambda item: len(item[0]), reverse=True))


def _forms(value: str) -> set[str]:
    """Return the value as plain text, JSON, HTML and URLs would show it."""
    return {value, json.dumps(value)[1:-1], html.escape(value), quote(value, safe="")} - {""}


def _replace(text: str, secrets: _Secrets, counts: Counter[str]) -> str:
    for secret, sources in secrets.items():
        found = text.count(secret)
        if found:
            text = text.replace(secret, _REDACTED)
            counts.update(dict.fromkeys(sources, found))
    return text


def _replace_all(data: Any, secrets: _Secrets, counts: Counter[str]) -> Any:
    if isinstance(data, str):
        return _replace(data, secrets, counts)
    if isinstance(data, list):
        return [_replace_all(item, secrets, counts) for item in data]
    if isinstance(data, dict):
        return {
            _replace(key, secrets, counts): _replace_all(item, secrets, counts)
            for key, item in data.items()
        }
    return data
