"""The golden case model (PRD §6.1)."""

from collections.abc import Mapping
from enum import StrEnum
from typing import Annotated, Any

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator


class CaseType(StrEnum):
    """What kind of question a case asks."""

    ANSWERABLE = "answerable"
    UNANSWERABLE = "unanswerable"
    TRICK = "trick"


def _not_blank(value: str) -> str:
    if not value.strip():
        raise ValueError("must not be blank")
    return value


NonBlankStr = Annotated[str, AfterValidator(_not_blank)]
LangCode = Annotated[str, Field(pattern=r"^[A-Za-z]{2,8}(-[A-Za-z0-9]{1,8})*$")]


class GoldenCase(BaseModel):
    """One test case: a question and what a correct RAG should do with it.

    Unknown fields are accepted; `warnings()` reports them.
    """

    model_config = ConfigDict(extra="allow", frozen=True)

    id: NonBlankStr
    question: NonBlankStr
    lang: LangCode = "en"
    type: CaseType = CaseType.ANSWERABLE
    expected_answer: str | None = None
    expected_chunk_ids: list[str] = Field(default_factory=list)
    must_refuse: bool = False
    pair_id: str | None = None
    tags: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _derive_must_refuse(cls, data: Any) -> Any:
        """Default `must_refuse` to true for unanswerable cases."""
        if isinstance(data, Mapping) and "must_refuse" not in data:
            return {**data, "must_refuse": data.get("type") == CaseType.UNANSWERABLE}
        return data

    def warnings(self) -> list[str]:
        """Return problems worth telling the user about that don't make the case invalid."""
        messages = [f"unknown field '{name}'" for name in self.model_extra or {}]
        if self.type is CaseType.UNANSWERABLE and not self.must_refuse:
            messages.append("type is 'unanswerable' but must_refuse is false")
        return messages
