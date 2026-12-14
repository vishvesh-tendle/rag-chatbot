"""Chooses the storage backend from settings (`STORAGE_BACKEND`).

Imports are lazy so a production install without ChromaDB never imports it, and a local
install without a database driver never needs one.
"""
from app.config import get_settings
from app.database.errors import BackendNotAvailable
from app.database.interfaces import DocumentRepository, FileStore, VectorStore


def _backend() -> str:
    backend = get_settings().storage_backend
    if backend == "supabase":
        raise BackendNotAvailable(
            "STORAGE_BACKEND='supabase' (database plus Supabase Storage) is added in Phase 3. "
            "Use 'postgres' with your Supabase DATABASE_URL meanwhile, or 'local'."
        )
    return backend


def documents() -> DocumentRepository:
    if _backend() == "postgres":
        from app.database.pg_repositories import PgDocuments

        return PgDocuments()
    from app.database import local_repositories

    return local_repositories  # a module satisfies the Protocol


def files() -> FileStore:
    if _backend() == "postgres":
        from app.database.pg_repositories import PgFiles

        return PgFiles()
    from app.database import local_repositories

    return local_repositories


def vectors() -> VectorStore:
    if _backend() == "postgres":
        from app.database.pg_vector_store import PgVectors

        return PgVectors()
    try:
        from app.database import local_vector_store
    except ImportError as exc:  # chromadb not installed
        raise BackendNotAvailable(
            f"The local vector store needs ChromaDB ({exc}). "
            "Install it with: pip install -r requirements-local.txt"
        ) from exc
    return local_vector_store
