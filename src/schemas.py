from pydantic import BaseModel, Field


class TextAnalysis(BaseModel):
    short_summary: str
    key_thoughts: list[str] = Field(min_length=3, max_length=3)
    short_helpful_response: str
