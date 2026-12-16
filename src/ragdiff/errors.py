"""Describe other people's exceptions without showing secrets (PRD D78, D85)."""

import traceback
from collections.abc import Container

from ragdiff.adapters.base import shorten
from ragdiff.redact import Redactor


def describe_error(error: BaseException, redactor: Redactor) -> str:
    """Return the type and message on one line: `KeyError: 'question'`."""
    text = shorten(redactor.error(str(error)))
    return f"{type(error).__name__}: {text}" if text else type(error).__name__


def format_traceback(error: BaseException, redactor: Redactor, hide: Container[str] = ()) -> str:
    """Return the redacted traceback. Print it only with --verbose and never store it.

    Starts at the first frame outside Python's importer and the files in `hide`.
    """
    trace = error.__traceback__
    while trace is not None:
        file = trace.tb_frame.f_code.co_filename
        if file not in hide and "importlib" not in file:
            break
        trace = trace.tb_next
    lines = traceback.format_exception(type(error), error, trace)
    text = redactor.error("".join(lines)).expandtabs(4)
    return "".join(char for char in text if char.isprintable() or char == "\n").rstrip("\n")
