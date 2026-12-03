"""Typed views of the three System One answer shapes."""

from typing import Annotated, Literal

from pydantic import BaseModel, Field, TypeAdapter


class ChoiceAnswer(BaseModel):
    type: Literal["choice"]
    choice: str
    probabilities: dict[str, float]
    confidence: float | None = None


class YesNoAnswer(BaseModel):
    type: Literal["noul"]
    probability_yes: float = Field(alias="noul")
    confidence: float | None = None


class ScoreAnswer(BaseModel):
    type: Literal["score"]
    score: float
    probabilities: dict[str, float]
    legend: dict[str, str]
    confidence: float | None = None


TypedAnswer = Annotated[
    ChoiceAnswer | YesNoAnswer | ScoreAnswer, Field(discriminator="type")
]
typed_answers = TypeAdapter(dict[str, TypedAnswer])
