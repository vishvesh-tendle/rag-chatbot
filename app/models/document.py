from pydantic import BaseModel


class DocumentRecord(BaseModel):
    id: str
    filename: str
    storage_path: str
    file_type: str
    chunk_count: int = 0
    chunk_size: int | None = None
    chunk_overlap: int | None = None
    created_at: str | None = None


class UploadResponse(BaseModel):
    document_id: str
    filename: str
    chunks_created: int
