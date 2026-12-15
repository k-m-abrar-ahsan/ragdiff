"""Map a target's JSON onto the response contract (PRD §6.2, D28)."""

from typing import Any

from ragdiff.adapters.base import (
    Citation,
    Context,
    MissingFieldError,
    TargetError,
    TargetResponse,
)
from ragdiff.config import ResponseMap

_MISSING = object()


def map_response(data: Any, paths: ResponseMap) -> TargetResponse:
    """Pick out the answer, contexts and citations. Raises `TargetError` naming a bad field."""
    contexts = _items(data, paths.contexts)
    citations = _items(data, paths.citations)
    return TargetResponse(
        answer=_text(data, paths.answer, "answer"),
        contexts=None if contexts is None else [_context(i, at, paths) for at, i in contexts],
        citations=None if citations is None else [_citation(i, at, paths) for at, i in citations],
    )


def _context(item: Any, at: str, paths: ResponseMap) -> Context:
    fields = paths.contexts_item
    return Context(
        id=_text(item, fields.id, "contexts_item.id", at, number_ok=True),
        text=_text(item, fields.text, "contexts_item.text", at),
    )


def _citation(item: Any, at: str, paths: ResponseMap) -> Citation:
    fields = paths.citations_item
    has_quote = _get(item, fields.quote) not in (None, _MISSING)
    return Citation(
        chunk_id=_text(item, fields.chunk_id, "citations_item.chunk_id", at, number_ok=True),
        quote=_text(item, fields.quote, "citations_item.quote", at) if has_quote else None,
    )


def _get(data: Any, path: str) -> Any:
    """Follow a dotted path through objects and lists: `choices.0.text`."""
    for key in path.split("."):
        if isinstance(data, dict) and key in data:
            data = data[key]
        elif isinstance(data, list) and key.isdecimal() and int(key) < len(data):
            data = data[int(key)]
        else:
            return _MISSING
    return data


def _items(data: Any, path: str) -> list[tuple[str, Any]] | None:
    """Return (path, item) pairs, or None if the list is missing or null."""
    value = _get(data, path)
    if value is None or value is _MISSING:
        return None
    if not isinstance(value, list):
        raise TargetError(f"response field '{path}' should be a list, got {_kind(value)}")
    return [(f"{path}.{index}.", item) for index, item in enumerate(value)]


def _text(data: Any, path: str, setting: str, at: str = "", *, number_ok: bool = False) -> str:
    value = _get(data, path)
    if value is _MISSING:
        raise MissingFieldError(f"{at}{path}", f"target.response_map.{setting}")
    if number_ok and isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    if not isinstance(value, str):
        raise TargetError(f"response field '{at}{path}' should be text, got {_kind(value)}")
    return value


def _kind(value: Any) -> str:
    names = {dict: "object", list: "list", str: "text", bool: "boolean", type(None): "null"}
    return names.get(type(value), "number")
