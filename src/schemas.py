from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

MAX_SUMMARY_LENGTH = 350
MAX_KEY_POINT_LENGTH = 150
MAX_RESPONSE_LENGTH = 200
KEY_POINTS_COUNT = 3


KeyPoint = Annotated[
    str,
    StringConstraints(
        min_length=1,
        max_length=MAX_KEY_POINT_LENGTH,
    ),
]


class TextAnalysis(BaseModel):
    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
    )

    short_summary: str = Field(
        min_length=1,
        max_length=MAX_SUMMARY_LENGTH,
    )

    key_thoughts: list[KeyPoint] = Field(
        min_length=KEY_POINTS_COUNT,
        max_length=KEY_POINTS_COUNT,
    )

    short_helpful_response: str = Field(
        min_length=1,
        max_length=MAX_RESPONSE_LENGTH,
    )
