from pydantic import BaseModel, Field, field_validator

MAX_QUESTION_CHARS = 2000
MAX_FILTER_KEYS = 8

from app.models.chunk import RetrievedChunk


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    # Optional per-request overrides so the UI's RAG Settings page works without a restart.
    top_k: int | None = Field(default=None, ge=1, le=20)
    threshold: float | None = Field(default=None, ge=-1, le=1)
    # Metadata filter, e.g. {"source": "leave_policy.txt"}
    filter: dict = Field(default_factory=dict)

    @field_validator("filter")
    @classmethod
    def _small_filter(cls, value: dict) -> dict:
        if len(value) > MAX_FILTER_KEYS:
            raise ValueError(f"A filter can have at most {MAX_FILTER_KEYS} keys.")
        return value


class ChatResponse(BaseModel):
    question: str
    answer: str
    sources: list[RetrievedChunk]
