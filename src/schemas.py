from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

MAX_SUMMARY_LENGTH = 350
MAX_KEY_POINT_LENGTH = 150
MAX_RESPONSE_LENGTH = 300
KEY_POINTS_COUNT = 3


class Category(StrEnum):
    SUPPORT = "support"
    FEEDBACK = "feedback"
    COMPLAINT = "complaint"
    SALES = "sales"
    GENERAL_QUESTION = "general_question"


class Sentiment(StrEnum):
    POSITIVE = "positive"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"
    MIXED = "mixed"


KeyPoint = Annotated[
    str,
    StringConstraints(
        min_length=1,
        max_length=MAX_KEY_POINT_LENGTH,
    ),
]


class BaseSchema(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )


class ClassificationResult(BaseSchema):
    summary: str = Field(min_length=1, max_length=MAX_SUMMARY_LENGTH)
    category: Category
    sentiment: Sentiment
    intent: str = Field(min_length=1, max_length=MAX_RESPONSE_LENGTH)

    key_points: list[KeyPoint] = Field(
        min_length=KEY_POINTS_COUNT,
        max_length=KEY_POINTS_COUNT,
    )


class GenerationResult(BaseSchema):
    final_answer: str = Field(
        min_length=1,
        max_length=MAX_RESPONSE_LENGTH,
    )


class TextAnalysis(ClassificationResult, GenerationResult):
    pass
