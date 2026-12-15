"""Call a RAG system over HTTP (PRD §6.4, D27, D69).

Nothing from httpx's exceptions, the request or an error response is ever repeated in a
message: each of them can contain header values. For the same reason errors are raised
outside `except` blocks, so the original exception isn't attached to them.
"""

import asyncio
import json
import re
from collections.abc import Mapping
from http import HTTPStatus
from types import TracebackType
from typing import Any, Self

import httpx

from ragdiff.adapters.base import TargetError, TargetReply
from ragdiff.adapters.mapping import map_response
from ragdiff.config import ConfigError, HttpTarget, expand_headers, secret_values

_PLACEHOLDER = re.compile(r"\{(question|lang)\}")
_HEADER_VALUE = re.compile(r"[\t\x20-\x7e]*")
_REDACTED = "***"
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
            raise TargetError(_describe_status(response.status_code))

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
        try:
            # httpx limits each read; this limits the whole request.
            async with asyncio.timeout(target.timeout_s):
                if target.method == "GET":
                    params = {key: _query_value(value) for key, value in body.items()}
                    return await self._client.get(url.copy_merge_params(params)), ""
                return await self._client.post(url, json=body), ""
        except (TimeoutError, httpx.TimeoutException):
            return None, f"no response within {target.timeout_s:g} seconds (target.timeout_s)"
        except httpx.ConnectError:
            # Not the whole URL, which may contain a password or key.
            port = f":{url.port}" if url.port else ""
            return None, f"could not connect to {url.host}{port}"
        except httpx.HTTPError as error:
            return None, f"request failed ({type(error).__name__})"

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


def _describe_status(status: int) -> str:
    try:
        phrase = f" {HTTPStatus(status).phrase}"
    except ValueError:
        phrase = ""
    hint = " (redirects are not followed)" if 300 <= status < 400 else _HINTS.get(status, "")
    return f"target returned HTTP {status}{phrase}{hint}"
