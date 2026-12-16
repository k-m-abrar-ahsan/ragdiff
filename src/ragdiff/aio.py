"""Run async code from the command line without waiting for stuck calls (PRD D79)."""

import asyncio
import os
import sys
from collections.abc import Coroutine
from typing import Any, NoReturn, TypeVar

import typer

T = TypeVar("T")


def run_async(main: Coroutine[Any, Any, T]) -> T:
    """Like `asyncio.run`, but doesn't wait for threads that are still busy."""
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(main)
    finally:
        loop.run_until_complete(_cancel(asyncio.all_tasks(loop)))
        loop.run_until_complete(loop.shutdown_asyncgens())
        loop.close()


async def _cancel(tasks: set[asyncio.Task[Any]]) -> None:
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


def leave(code: int, running_calls: int, *, warn: bool = True) -> NoReturn:
    """Exit with `code`, cutting off sync calls that still run, which Python would wait for."""
    if running_calls and warn:
        calls = "call was" if running_calls == 1 else "calls were"
        typer.echo(f"Warning: {running_calls} timed-out {calls} still running", err=True)
    if running_calls:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
    raise typer.Exit(code)
