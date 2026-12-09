"""Document ingestion: store the file, then load -> chunk -> embed -> store vectors."""
from pathlib import Path

from app.database import repositories, vector_store
from app.models.document import UploadResponse
from app.rag.chunk_config import ChunkConfig, default_config
from app.rag.document_loader import SUPPORTED, load_bytes
from app.rag.rag_pipeline import index_documents


def ingest_file(data: bytes, filename: str, config: ChunkConfig | None = None) -> UploadResponse:
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED:
        raise ValueError(f"Unsupported file type '{ext}'. Supported: {sorted(SUPPORTED)}")
    cfg = config or default_config()

    # Parse first so a bad file is rejected before anything is stored.
    docs = load_bytes(data, filename)
    if not docs:
        raise ValueError("No extractable text found (is this a scanned PDF?).")

    document_id = repositories.new_document_id()
    storage_path = repositories.save_file(document_id, filename, data)
    repositories.create_document(document_id, filename, storage_path, ext.lstrip("."),
                                 cfg.chunk_size, cfg.chunk_overlap)
    try:
        count = index_documents(document_id, docs, cfg)
    except Exception:
        # Don't leave a half-indexed document behind.
        remove_document(document_id)
        raise

    repositories.set_chunk_count(document_id, count)
    return UploadResponse(document_id=document_id, filename=Path(filename).name, chunks_created=count)


def remove_document(document_id: str) -> bool:
    vector_store.delete_document_chunks(document_id)
    return repositories.delete_document(document_id)


def reindex_all() -> dict:
    """Rebuild the whole index from the stored original files.

    Use after changing EMBEDDING_MODEL / EMBEDDING_PROVIDER (notebook 04, mistake 6).
    """
    vector_store.reset_collection()
    done, failed = 0, []
    for doc in repositories.list_documents():
        try:
            cfg = ChunkConfig(doc["chunk_size"] or default_config().chunk_size,
                              doc["chunk_overlap"] if doc["chunk_overlap"] is not None
                              else default_config().chunk_overlap)
            docs = load_bytes(repositories.read_file(doc["storage_path"]), doc["filename"])
            count = index_documents(doc["id"], docs, cfg)
            repositories.set_chunk_count(doc["id"], count)
            done += 1
        except Exception as exc:  # keep going; report at the end
            failed.append({"filename": doc["filename"], "error": str(exc)})
    return {"reindexed": done, "failed": failed}
