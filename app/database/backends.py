"""Chooses the storage backend from settings (`STORAGE_BACKEND`).

Imports are lazy so a production install without ChromaDB never imports it.
"""
from app.config import get_settings
from app.database.errors import BackendNotAvailable
from app.database.interfaces import DocumentRepository, FileStore, VectorStore


def _check() -> str:
    backend = get_settings().storage_backend
    if backend == "local":
        return backend
    raise BackendNotAvailable(
        f"STORAGE_BACKEND={backend!r} is not available yet. Use 'local'; "
        "the Supabase backend is added in Phase 1 of the migration."
    )


def documents() -> DocumentRepository:
    _check()
    from app.database import local_repositories

    return local_repositories  # a module satisfies the Protocol


def files() -> FileStore:
    _check()
    from app.database import local_repositories

    return local_repositories


def vectors() -> VectorStore:
    _check()
    try:
        from app.database import local_vector_store
    except ImportError as exc:  # chromadb not installed
        raise BackendNotAvailable(
            f"The local vector store needs ChromaDB ({exc}). "
            "Install it with: pip install -r requirements-local.txt"
        ) from exc
    return local_vector_store
