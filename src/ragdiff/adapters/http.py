"""Call a RAG system over HTTP (PRD §6.4, D27, D69-D71).

Nothing from httpx's exceptions or the request is ever repeated in a message, since both can
contain header values. For the same reason errors are raised outside `except` blocks, so the
original exception isn't attached to them. Error bodies are shown only after redaction.
"""

import asyncio
import html
import json
import re
from collections.abc import Mapping
from http import HTTPStatus
from types import TracebackType
from typing import Any, Self
from urllib.parse import quote

import httpx

from ragdiff.adapters.base import TargetError, TargetReply
from ragdiff.adapters.mapping import map_response
from ragdiff.config import ConfigError, HttpTarget, expand_headers, secret_values

_PLACEHOLDER = re.compile(r"\{(question|lang)\}")
_HEADER_VALUE = re.compile(r"[\t\x20-\x7e]*")
_REDACTED = "***"
_MAX_BODY_SHOWN = 200
_MAX_REDIRECTS = 5
_REDIRECTS = {301, 302, 303, 307, 308}
_HINTS = {401: " (check target.headers)", 403: " (check target.headers)"}


class HttpAdapter:
    """Sends each question as one HTTP request. Use as an async context manager."""

    def __init__(self, target: HttpTarget, environ: Mapping[str, str]) -> None:
        """Expand the headers. Raises `ConfigError` if one can't be used."""
        self._target = target
        self._secrets = secret_values(target.headers.values(), environ)
        headers = {}
        for name, secret in expand_headers(target.headers, environ).items():
            headers[name] = secret.get_secret_value()
            # httpx would raise an error that contains the value.
            if not _HEADER_VALUE.fullmatch(headers[name]):
                raise ConfigError(
                    f"target.headers.{name}: value has a line break or a character "
                    "not allowed in headers"
                )
        self._error_secrets = _with_escaped_forms(
            {*headers.values(), *secret_values(target.headers.values(), environ, min_length=1)}
        )
        self._client = httpx.AsyncClient(headers=headers, timeout=target.timeout_s)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close open connections."""
        await self._client.aclose()

    async def ask(self, question: str, lang: str) -> TargetReply:
        """Send one question. Raises `TargetError` if there is no usable answer."""
        body = _fill(self._target.body, {"question": question, "lang": lang})
        response, problem = await self._send(body)
        if response is None:
            raise TargetError(problem)
        if not response.is_success:
            raise TargetError(self._describe_failure(response))

        valid = True
        try:
            data = response.json()
        except ValueError:
            valid = False
        if not valid:
            raise TargetError("target response is not valid JSON")

        data = self._redact(data)
        return TargetReply(map_response(data, self._target.response_map), data)

    async def _send(self, body: dict[str, Any]) -> tuple[httpx.Response | None, str]:
        """Return the response, or None and what went wrong."""
        target = self._target
        url = httpx.URL(target.url)
        payload: dict[str, Any] | None = body
        method: str = target.method
        if method == "GET":
            url = url.copy_merge_params({key: _query_value(v) for key, v in body.items()})
            payload = None
        try:
            # httpx limits each read; this limits the whole exchange, redirects included.
            async with asyncio.timeout(target.timeout_s):
                for _ in range(_MAX_REDIRECTS + 1):
                    response = await self._client.request(method, url, json=payload)
                    location = response.headers.get("location")
                    if response.status_code not in _REDIRECTS or not location:
                        return response, ""
                    new_url, problem = self._redirect(url, location)
                    if new_url is None:
                        return None, problem
                    url = new_url
                    if response.status_code == 303:
                        method, payload = "GET", None
                return None, f"target redirected more than {_MAX_REDIRECTS} times"
        except (TimeoutError, httpx.TimeoutException):
            return None, f"no response within {target.timeout_s:g} seconds (target.timeout_s)"
        except httpx.ConnectError:
            return None, f"could not connect to {_address(url)}"
        except (httpx.HTTPError, httpx.InvalidURL) as error:
            return None, f"request failed ({type(error).__name__})"

    def _redirect(self, url: httpx.URL, location: str) -> tuple[httpx.URL | None, str]:
        """Return where to go next, or None and why not. Headers must not reach other hosts."""
        new = url.join(location)
        same_origin = (new.scheme, new.host, new.port) == (url.scheme, url.host, url.port)
        # `port` is None for a scheme's default port, so this is 80 to 443 only.
        upgrade = (
            (url.scheme, new.scheme) == ("http", "https")
            and new.host == url.host
            and url.port is None
            and new.port is None
        )
        if same_origin or upgrade:
            return new.copy_with(username=url.username, password=url.password), ""
        place = self._redact_error(f"{new.scheme}://{_address(new)}")
        return None, (
            f"target redirected to a different address, {place}, which is not followed "
            "(set target.url to the final address if you trust it)"
        )

    def _describe_failure(self, response: httpx.Response) -> str:
        status = response.status_code
        hint = _HINTS.get(status, "")
        # Redact before cutting, which could leave part of a secret.
        text = " ".join(self._redact_error(response.text).split())
        text = "".join(char for char in text if char.isprintable() or char in "\u200c\u200d")
        if text:
            end = "…" if len(text) > _MAX_BODY_SHOWN else ""
            return f"target returned HTTP {status}{hint}: {text[:_MAX_BODY_SHOWN]}{end}"
        try:
            phrase = f" {HTTPStatus(status).phrase}"
        except ValueError:
            phrase = ""
        return f"target returned HTTP {status}{phrase}{hint}"

    def _redact_error(self, text: str) -> str:
        """Remove every header value. Stricter than `_redact`: no answer can be damaged here."""
        for secret in self._error_secrets:
            text = text.replace(secret, _REDACTED)
        return text

    def _redact(self, data: Any) -> Any:
        """Remove secrets that the target repeated in its response."""
        if isinstance(data, str):
            for secret in self._secrets:
                data = data.replace(secret, _REDACTED)
            return data
        if isinstance(data, list):
            return [self._redact(item) for item in data]
        if isinstance(data, dict):
            return {self._redact(key): self._redact(value) for key, value in data.items()}
        return data


def _fill(template: Any, values: Mapping[str, str]) -> Any:
    """Replace {question} and {lang} in every string. Other braces are left alone."""
    if isinstance(template, str):
        # One pass, so a question that contains "{lang}" is sent as it is.
        return _PLACEHOLDER.sub(lambda match: values[match[1]], template)
    if isinstance(template, list):
        return [_fill(item, values) for item in template]
    if isinstance(template, dict):
        return {key: _fill(value, values) for key, value in template.items()}
    return template


def _query_value(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _address(url: httpx.URL) -> str:
    """Return host and port only, since a URL may contain a password or key."""
    return f"{url.host}:{url.port}" if url.port else url.host


def _with_escaped_forms(values: set[str]) -> list[str]:
    """Add each value as JSON, HTML and URLs would show it. Longest first."""
    forms = set()
    for value in values:
        forms |= {value, json.dumps(value)[1:-1], html.escape(value), quote(value, safe="")}
    return sorted(forms - {""}, key=len, reverse=True)
