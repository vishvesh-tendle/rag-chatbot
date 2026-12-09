from pydantic import BaseModel, Field

from app.models.chunk import RetrievedChunk


class ChatRequest(BaseModel):
    question: str = Field(min_length=1)
    # Optional per-request overrides so the UI's RAG Settings page works without a restart.
    top_k: int | None = Field(default=None, ge=1, le=20)
    threshold: float | None = Field(default=None, ge=-1, le=1)
    # Metadata filter, e.g. {"source": "leave_policy.txt"}
    filter: dict = Field(default_factory=dict)


class ChatResponse(BaseModel):
    question: str
    answer: str
    sources: list[RetrievedChunk]
