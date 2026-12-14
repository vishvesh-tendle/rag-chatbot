"""Vector operations for whichever backend is configured.

Keeps the function names the rest of the app already uses and forwards each call to the
backend chosen by `STORAGE_BACKEND` (see `backends.py`). The collection records which
embedding model built it; a mismatch raises `EmbeddingModelMismatch`.
"""
from langchain_core.documents import Document

from app.database import backends
from app.database.errors import EmbeddingModelMismatch  # noqa: F401  (re-exported)


def insert_chunks(document_id: str, chunks: list[Document], vectors: list[list[float]]) -> int:
    return backends.vectors().insert_chunks(document_id, chunks, vectors)


def search(query_vector: list[float], k: int, filter: dict | None = None) -> list[dict]:
    """Nearest chunks by cosine distance. `similarity` = 1 - distance (higher is better)."""
    return backends.vectors().search(query_vector, k, filter)


def delete_document_chunks(document_id: str) -> None:
    backends.vectors().delete_document_chunks(document_id)


def reset_collection() -> None:
    """Drop the whole index (used when re-embedding with a different model)."""
    backends.vectors().reset_collection()


def count() -> int:
    return backends.vectors().count()
