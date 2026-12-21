from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

MAX_MEANING_LENGTH = 400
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


class ExtractionResult(BaseSchema):
    meaning: str = Field(min_length=1, max_length=MAX_MEANING_LENGTH)


class ClassificationResult(BaseSchema):
    category: Category
    sentiment: Sentiment
    intent: str = Field(min_length=1, max_length=MAX_RESPONSE_LENGTH)


class StructuredResult(BaseSchema):
    summary: str = Field(
        min_length=1,
        max_length=300,
    )

    key_points: list[KeyPoint] = Field(
        min_length=3,
        max_length=3,
    )


class GenerationResult(BaseSchema):
    final_answer: str = Field(
        min_length=1,
        max_length=MAX_RESPONSE_LENGTH,
    )


class SelfCheckResult(BaseSchema):
    is_valid: bool
    issues: list[str] = Field(max_length=5)

    @model_validator(mode="after")
    def check_consistency(self):
        if self.is_valid and self.issues:
            raise ValueError("Valid result must not contain issues")

        if not self.is_valid and not self.issues:
            raise ValueError("Invalid result must contain issues")

        return self


class TextAnalysis(
    ClassificationResult,
    StructuredResult,
    GenerationResult,
):
    pass


class PipelineStatus(StrEnum):
    SUCCESS = "success"
    PARTIAL = "partial"
    FAILED = "failed"
    REVIEW_REQUIRED = "review_required"


class PipelineError(BaseSchema):
    step: str
    error_type: str
    message: str


class ResilientPipelineResult(BaseSchema):
    status: PipelineStatus = PipelineStatus.FAILED

    extraction: ExtractionResult | None = None
    classification: ClassificationResult | None = None
    structured: StructuredResult | None = None
    generation: GenerationResult | None = None
    self_check: SelfCheckResult | None = None

    analysis: TextAnalysis | None = None

    errors: list[PipelineError] = Field(
        default_factory=list,
    )

    completed_steps: list[str] = Field(
        default_factory=list,
    )
