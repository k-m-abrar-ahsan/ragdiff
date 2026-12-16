"""Call a RAG system as a Python function (PRD §6.4, D74-D78).

The function's own exception is never attached to the errors raised here, because it may
contain secrets. That is why they are raised outside `except` blocks.
"""

import asyncio
import importlib
import inspect
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ragdiff.adapters.base import TargetError, TargetReply, shorten
from ragdiff.adapters.mapping import map_response
from ragdiff.config import ConfigError, PythonTarget, ResponseMap
from ragdiff.redact import Redactor


class PythonAdapter:
    """Calls `fn(question, lang)`, which may be a normal or an async function."""

    def __init__(self, target: PythonTarget, folder: Path, redactor: Redactor) -> None:
        """Import the callable relative to `folder`, the config file's folder.

        Raises `ConfigError` if it can't be imported.
        """
        self._timeout_s = target.timeout_s
        self._function = _load(target.callable, folder, redactor)
        self._redactor = redactor

    async def aclose(self) -> None:
        """Nothing to close."""

    async def ask(self, question: str, lang: str) -> TargetReply:
        """Call the function once. Raises `TargetError` if there is no usable answer.

        On a timeout an async call is cancelled. Python can't stop a thread, so a sync call
        is reported as timed out but finishes in the background.
        """
        result, problem = None, ""
        try:
            async with asyncio.timeout(self._timeout_s) as limit:
                result = await self._call(question, lang)
        except (Exception, SystemExit) as error:
            if isinstance(error, TimeoutError) and limit.expired():
                problem = f"no response within {self._timeout_s:g} seconds (target.timeout_s)"
            else:
                problem = f"callable raised {_describe(error, self._redactor)}"
        if problem:
            raise TargetError(problem)

        if not isinstance(result, dict):
            raise TargetError(f"callable should return a dict, got {type(result).__name__}")
        data = None
        try:
            data = self._redactor.data(json.loads(json.dumps(result, default=str)))
        except Exception:
            problem = "callable returned data that can't be saved as JSON"
        if problem:
            raise TargetError(problem)
        return TargetReply(map_response(data, ResponseMap()), data)

    async def _call(self, question: str, lang: str) -> Any:
        if _is_async(self._function):
            return await self._function(question, lang)
        result, error = await asyncio.to_thread(_catch, self._function, question, lang)
        if error is not None:
            raise error
        return await result if inspect.isawaitable(result) else result


def _load(path: str, folder: Path, redactor: Redactor) -> Callable[..., Any]:
    module_name, _, attribute = path.partition(":")
    # Absolute, and left in place, because the function may import more when it is called.
    root = str(folder.resolve())
    if sys.path[:1] != [root]:
        sys.path.insert(0, root)
    importlib.invalidate_caches()
    found: Any = None
    problem = ""
    try:
        found = importlib.import_module(module_name)
    except (Exception, SystemExit) as error:
        problem = _describe(error, redactor)
    if problem:
        raise ConfigError(f"target.callable: cannot import '{module_name}': {problem}")
    for name in attribute.split("."):
        if not hasattr(found, name):
            raise ConfigError(f"target.callable: '{module_name}' has no '{attribute}'")
        found = getattr(found, name)
    if not callable(found):
        raise ConfigError(f"target.callable: '{path}' is not callable")
    function: Callable[..., Any] = found
    return function


def _is_async(function: Callable[..., Any]) -> bool:
    call = getattr(function, "__call__", None)  # noqa: B004  (objects with an async __call__)
    return inspect.iscoroutinefunction(function) or inspect.iscoroutinefunction(call)


def _catch(
    function: Callable[..., Any], question: str, lang: str
) -> tuple[Any, BaseException | None]:
    """Return the result or the exception. A future can't carry `StopIteration`."""
    try:
        return function(question, lang), None
    except (Exception, SystemExit) as error:
        return None, error


def _describe(error: BaseException, redactor: Redactor) -> str:
    text = shorten(redactor.error(str(error)))
    return f"{type(error).__name__}: {text}" if text else type(error).__name__
