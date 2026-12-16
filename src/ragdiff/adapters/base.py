"""What a target must return, and how it is asked (PRD §6.2)."""

import unicodedata
from dataclasses import dataclass
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict


class Context(BaseModel):
    """A retrieved chunk."""

    model_config = ConfigDict(frozen=True)

    id: str
    text: str


class Citation(BaseModel):
    """A chunk the answer cites, optionally with the quoted text."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    quote: str | None = None


class TargetResponse(BaseModel):
    """One answer from the target. The order of `contexts` is the retrieval rank.

    `contexts` and `citations` are None when the target didn't return them, which is not
    the same as returning an empty list (D12).
    """

    model_config = ConfigDict(frozen=True)

    answer: str
    contexts: list[Context] | None = None
    citations: list[Citation] | None = None


@dataclass(frozen=True)
class TargetReply:
    """A parsed response, with the JSON it came from for storage."""

    response: TargetResponse
    raw: Any


class TargetError(Exception):
    """The target failed on one case. The message is safe to store and print.

    `traceback` is set when a Python target raised. Show it only with --verbose, and never
    store it.
    """

    def __init__(self, message: str, traceback: str | None = None) -> None:
        super().__init__(message)
        self.traceback = traceback


class FieldError(TargetError):
    """A field of the response can't be used. `setting` says where it is looked up."""

    def __init__(self, message: str, setting: str) -> None:
        super().__init__(message)
        self.setting = setting


class MissingFieldError(FieldError):
    """The response lacks a required field."""

    def __init__(self, path: str, setting: str) -> None:
        super().__init__(f"response has no '{path}'", setting)


@dataclass(frozen=True)
class FieldReport:
    """Whether one field of the contract was found. Both are None if it wasn't returned."""

    name: str
    setting: str
    found: str | None = None
    problem: str | None = None


def shorten(text: str, limit: int = 200) -> str:
    """Make text from the target fit on one line, without control characters."""
    text = " ".join(text.split())
    text = "".join(char for char in text if char.isprintable() or char in "\u200c\u200d")
    if len(text) <= limit:
        return text
    # Don't cut between a letter and its vowel sign, which would change the letter.
    while limit > 0 and unicodedata.category(text[limit]).startswith("M"):
        limit -= 1
    return f"{text[:limit]}…"


class Adapter(Protocol):
    """Asks the target one question."""

    async def ask(self, question: str, lang: str) -> TargetReply:
        """Return the target's reply. Raises `TargetError` if it can't be used."""
        ...

    async def fetch(self, question: str, lang: str) -> Any:
        """Return the target's redacted JSON as it is, before `response_map` is applied."""
        ...

    def running_calls(self) -> int:
        """Return how many timed-out calls are still running and can't be stopped (D76)."""
        ...

    async def aclose(self) -> None:
        """Release connections."""
        ...
