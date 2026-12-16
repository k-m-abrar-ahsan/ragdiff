"""Call a RAG system as a Python function (PRD §6.4, D74-D78, D85).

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

from ragdiff.adapters.base import TargetError, TargetReply
from ragdiff.adapters.mapping import map_response
from ragdiff.config import ConfigError, PythonTarget, ResponseMap
from ragdiff.errors import describe_error, format_traceback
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
        self._running: set[object] = set()

    async def aclose(self) -> None:
        """Nothing to close."""

    def running_calls(self) -> int:
        """Return how many sync calls are still running in the background."""
        return len(self._running)

    async def ask(self, question: str, lang: str) -> TargetReply:
        """Call the function once. Raises `TargetError` if there is no usable answer."""
        data = await self.fetch(question, lang)
        return TargetReply(map_response(data, ResponseMap()), data)

    async def fetch(self, question: str, lang: str) -> Any:
        """Call the function once and return the redacted result. Raises `TargetError`.

        On a timeout an async call is cancelled. Python can't stop a thread, so a sync call
        is reported as timed out but finishes in the background.
        """
        result, problem, trace = None, "", None
        try:
            async with asyncio.timeout(self._timeout_s) as limit:
                result = await self._call(question, lang)
        except (Exception, SystemExit) as error:
            if isinstance(error, TimeoutError) and limit.expired():
                problem = f"no response within {self._timeout_s:g} seconds (target.timeout_s)"
            else:
                problem = f"callable raised {describe_error(error, self._redactor)}"
                trace = format_traceback(error, self._redactor, hide=[__file__])
        if problem:
            raise TargetError(problem, trace)

        if not isinstance(result, dict):
            raise TargetError(f"callable should return a dict, got {type(result).__name__}")
        data = None
        try:
            data = self._redactor.response(json.loads(json.dumps(result, default=str)))
        except Exception:
            problem = "callable returned data that can't be saved as JSON"
        if problem:
            raise TargetError(problem)
        return data

    async def _call(self, question: str, lang: str) -> Any:
        try:
            if _is_async(self._function):
                return await self._function(question, lang)
            result, error = await asyncio.to_thread(self._catch, question, lang)
            if error is not None:
                raise error
            return await result if inspect.isawaitable(result) else result
        except asyncio.CancelledError as error:
            task = asyncio.current_task()
            if task is not None and task.cancelling():
                raise
            # The function raised it by itself, which must not stop the whole run.
            raise RuntimeError("the call was cancelled") from error

    def _catch(self, question: str, lang: str) -> tuple[Any, BaseException | None]:
        """Return the result or the exception. A future can't carry `StopIteration`."""
        call = object()
        self._running.add(call)
        try:
            return self._function(question, lang), None
        except (Exception, SystemExit) as error:
            return None, error
        finally:
            self._running.discard(call)


def _load(path: str, folder: Path, redactor: Redactor) -> Callable[..., Any]:
    module_name, _, attribute = path.partition(":")
    # Absolute, and left in place, because the function may import more when it is called.
    root = str(folder.resolve())
    if sys.path[:1] != [root]:
        sys.path.insert(0, root)
    importlib.invalidate_caches()
    found: Any = None
    problem, trace = "", ""
    try:
        found = importlib.import_module(module_name)
    except (Exception, SystemExit) as error:
        problem = describe_error(error, redactor)
        trace = format_traceback(error, redactor, hide=[__file__])
    if problem:
        raise ConfigError(f"target.callable: cannot import '{module_name}': {problem}", trace)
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
