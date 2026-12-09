from pydantic import BaseModel


class RetrievedChunk(BaseModel):
    id: str
    document_id: str
    content: str
    metadata: dict
    similarity: float  # cosine similarity, higher = more similar
