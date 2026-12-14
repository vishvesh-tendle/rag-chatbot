from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from app.api.auth import limit_read, limit_upload
from app.api.dependencies import settings_dep
from app.config import Settings
from app.database import repositories
from app.models.document import DocumentRecord, UploadResponse
from app.rag.chunk_config import ChunkConfig, default_config
from app.services.ingestion_service import ingest_file, remove_document

router = APIRouter(prefix="/documents", tags=["documents"])


# Plain `def` (not async): embedding is CPU-bound and blocking, so FastAPI runs these
# routes in a thread pool and the server stays responsive.
@router.post("/upload", response_model=UploadResponse, dependencies=[Depends(limit_upload)])
def upload(
    file: UploadFile = File(...),
    chunk_size: int | None = Form(None),
    chunk_overlap: int | None = Form(None),
    s: Settings = Depends(settings_dep),
):
    data = file.file.read()
    if len(data) > s.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"File is larger than {s.max_upload_mb} MB.")
    if not data:
        raise HTTPException(400, "The uploaded file is empty.")

    try:
        base = default_config()
        config = ChunkConfig(
            chunk_size or base.chunk_size,
            base.chunk_overlap if chunk_overlap is None else chunk_overlap,
        )
        return ingest_file(data, file.filename or "upload", config)
    except ValueError as exc:
        raise HTTPException(400, str(exc))


@router.get("", response_model=list[DocumentRecord], dependencies=[Depends(limit_read)])
def list_docs():
    return repositories.list_documents()


@router.delete("/{document_id}", dependencies=[Depends(limit_read)])
def delete_doc(document_id: str):
    if not remove_document(document_id):
        raise HTTPException(404, "Document not found.")
    return {"deleted": document_id}
