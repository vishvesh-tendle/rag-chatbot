"""Document registry and original-file storage, for whichever backend is configured.

This module keeps the function names the rest of the app already uses and forwards each call
to the backend chosen by `STORAGE_BACKEND` (see `backends.py`).
"""
from app.database import backends


def init_db() -> None:
    backends.documents().init_db()


def new_document_id() -> str:
    return backends.documents().new_document_id()


def create_document(document_id: str, filename: str, storage_path: str, file_type: str,
                    chunk_size: int | None, chunk_overlap: int | None) -> dict:
    return backends.documents().create_document(
        document_id, filename, storage_path, file_type, chunk_size, chunk_overlap
    )


def set_chunk_count(document_id: str, count: int) -> None:
    backends.documents().set_chunk_count(document_id, count)


def get_document(document_id: str) -> dict | None:
    return backends.documents().get_document(document_id)


def list_documents() -> list[dict]:
    return backends.documents().list_documents()


def delete_document(document_id: str) -> bool:
    return backends.documents().delete_document(document_id)


def save_file(document_id: str, filename: str, data: bytes) -> str:
    return backends.files().save_file(document_id, filename, data)


def read_file(storage_path: str) -> bytes:
    return backends.files().read_file(storage_path)
