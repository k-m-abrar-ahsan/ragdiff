"""Keep secrets out of stored results and messages (PRD D69, D70, D78)."""

import html
import json
import re
from collections.abc import Iterable, Mapping
from typing import Any
from urllib.parse import quote

from ragdiff.config import Config, HttpTarget, expand_secret, referenced_variables

_REDACTED = "***"
# Shorter values are unlikely to be secrets, and removing them could damage real answers.
_MIN_LENGTH = 8
_SECRET_VARIABLE = re.compile(r"key|token|secret|password", re.IGNORECASE)
_SECRET_HEADER = re.compile(r"cookie|key|token|secret|password|auth", re.IGNORECASE)
_HEADER_PARTS = re.compile(r"[\s;,=]+")


class Redactor:
    """Replaces secret values with `***`.

    The environment is read on every call, because a Python target may load more variables
    when it is imported.
    """

    def __init__(self, config: Config, environ: Mapping[str, str]) -> None:
        self._environ = environ
        self._referenced = referenced_variables(config.model_dump_json())
        headers = config.target.headers if isinstance(config.target, HttpTarget) else {}
        self._headers = {
            name: template for name, template in headers.items() if _SECRET_HEADER.search(name)
        }

    def error(self, text: str) -> str:
        """Redact a message. Also removes short secrets that the config refers to."""
        return _replace(text, self._secrets(min_length=1))

    def data(self, data: Any) -> Any:
        """Redact every string in JSON data. Values under 8 characters are left alone."""
        return _replace_all(data, self._secrets(_MIN_LENGTH))

    def _secrets(self, min_length: int) -> list[str]:
        """Return what to remove, longest first so that no part of a longer value is left."""
        named = {value for name, value in self._environ.items() if _SECRET_VARIABLE.search(name)}
        configured = {self._environ[name] for name in self._referenced if name in self._environ}
        for name, template in self._headers.items():
            if referenced_variables(template) <= self._environ.keys():
                value = expand_secret(name, template, self._environ).get_secret_value()
                configured.add(value)
                # "Bearer abc": the target may repeat only the token.
                named.update(_HEADER_PARTS.split(value))
        values = _at_least(_MIN_LENGTH, named) | _at_least(min_length, configured)
        return sorted({form for value in values for form in _forms(value)}, key=len, reverse=True)


def _at_least(length: int, values: Iterable[str]) -> set[str]:
    return {value.strip() for value in values if len(value.strip()) >= length}


def _forms(value: str) -> set[str]:
    """Return the value as plain text, JSON, HTML and URLs would show it."""
    return {value, json.dumps(value)[1:-1], html.escape(value), quote(value, safe="")}


def _replace(text: str, secrets: list[str]) -> str:
    for secret in secrets:
        text = text.replace(secret, _REDACTED)
    return text


def _replace_all(data: Any, secrets: list[str]) -> Any:
    if isinstance(data, str):
        return _replace(data, secrets)
    if isinstance(data, list):
        return [_replace_all(item, secrets) for item in data]
    if isinstance(data, dict):
        return {_replace(key, secrets): _replace_all(item, secrets) for key, item in data.items()}
    return data
