"""What a target must return (PRD §6.2)."""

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
