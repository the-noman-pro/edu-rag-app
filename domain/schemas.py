"""Structured output schemas for LLM responses.

Using .with_structured_output() gives guaranteed schema, type safety,
and automatic retry logic if the LLM returns malformed output — unlike
raw string parsing with .strip().
"""

from pydantic import BaseModel, Field


class ExtractedTopic(BaseModel):
    """Schema for topic extraction from a user question."""

    topic: str = Field(
        description="The main topic extracted from the question, in 2-3 words, suitable for a Wikipedia search."
    )


class ExtractedExpression(BaseModel):
    """Schema for math expression extraction from a user question."""

    expression: str = Field(
        description="The mathematical expression extracted from the question, e.g. '2+3', '12*5', '144/12'."
    )
