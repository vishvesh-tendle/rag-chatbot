"""What the rest of the app may assume about storage, whichever backend is configured.

Three small interfaces. The `local` backend (SQLite + files + Chroma) implements them with
the modules `local_repositories` and `local_vector_store`; the `postgres` backend (pgvector)
implements them in `pg_repositories` and `pg_vector_store`. Both pass
`tests/test_backend_contract.py`. The postgres backend is per user: every call acts for the
current owner (`owner.py`), so `count()` and `reset_collection()` cover that user's chunks.

Rows are plain dicts with the keys: id, filename, storage_path, file_type, chunk_count,
chunk_size, chunk_overlap, created_at. Search results are dicts with: id, document_id,
content, metadata, similarity (1 - cosine distance, higher is better).
"""
from typing import Protocol

from langchain_core.documents import Document


class DocumentRepository(Protocol):
    def init_db(self) -> None: ...

    def new_document_id(self) -> str: ...

    def create_document(self, document_id: str, filename: str, storage_path: str, file_type: str,
                        chunk_size: int | None, chunk_overlap: int | None) -> dict: ...

    def set_chunk_count(self, document_id: str, count: int) -> None: ...

    def get_document(self, document_id: str) -> dict | None: ...

    def list_documents(self) -> list[dict]:
        """Newest first."""
        ...

    def delete_document(self, document_id: str) -> bool:
        """Remove the row and any stored file. False if there was no such document."""
        ...


class FileStore(Protocol):
    def save_file(self, document_id: str, filename: str, data: bytes) -> str:
        """Store the original upload and return an opaque `storage_path`. Any directory
        part of `filename` is discarded."""
        ...

    def read_file(self, storage_path: str) -> bytes: ...


class VectorStore(Protocol):
    def insert_chunks(self, document_id: str, chunks: list[Document],
                      vectors: list[list[float]]) -> int: ...

    def search(self, query_vector: list[float], k: int, filter: dict | None = None) -> list[dict]:
        """Nearest chunks first. `filter` is an equality match on chunk metadata."""
        ...

    def delete_document_chunks(self, document_id: str) -> None: ...

    def reset_collection(self) -> None: ...

    def count(self) -> int: ...
