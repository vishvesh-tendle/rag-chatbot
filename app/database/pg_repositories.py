"""Postgres backend: document registry and original-file storage.

Every call runs as the current owner (see `owner.py`). Row level security enforces that, and
the queries also name the owner, so a mistake in one layer does not expose another user's rows.
"""
import uuid
from pathlib import Path

import psycopg

from app.config import get_settings
from app.database.errors import OwnerRequired
from app.database.file_stores import DiskFileStore
from app.database.owner import current_owner
from app.database.pg import owner_cursor

_COLUMNS = "id, filename, storage_path, file_type, chunk_count, chunk_size, chunk_overlap, created_at"


def embedding_tag() -> str:
    s = get_settings()
    return f"{s.embedding_provider}:{s.embedding_model}"


def _row(r: dict) -> dict:
    return {**r, "id": str(r["id"]), "created_at": r["created_at"].isoformat(timespec="seconds")}


def _disk() -> DiskFileStore:
    return DiskFileStore(get_settings().uploads_dir)


class PgFiles:
    """Original uploads, kept per owner under `<owner>/<document>/<file name>`."""

    def save_file(self, document_id: str, filename: str, data: bytes) -> str:
        owner = current_owner()
        safe_name = Path(filename).name or "upload"
        path = f"{owner}/{uuid.UUID(document_id)}/{safe_name}"
        _disk().put(path, data)
        return path

    def read_file(self, storage_path: str) -> bytes:
        if not storage_path.startswith(f"{current_owner()}/"):
            raise PermissionError("That file belongs to another user.")
        return _disk().get(storage_path)


class PgDocuments:
    def init_db(self) -> None:
        # No database call here: a serverless cold start must not fail because the database
        # is briefly unreachable. /health reports connectivity instead.
        get_settings().uploads_dir.mkdir(parents=True, exist_ok=True)

    def new_document_id(self) -> str:
        return str(uuid.uuid4())

    def create_document(self, document_id: str, filename: str, storage_path: str, file_type: str,
                        chunk_size: int | None, chunk_overlap: int | None) -> dict:
        owner = current_owner()
        try:
            with owner_cursor() as cur:
                cur.execute(
                    f"insert into public.documents (id, owner_id, filename, storage_path, file_type,"
                    f" status, chunk_size, chunk_overlap, embedding_model)"
                    f" values (%s, %s, %s, %s, %s, 'processing', %s, %s, %s) returning {_COLUMNS}",
                    (document_id, owner, Path(filename).name, storage_path, file_type,
                     chunk_size, chunk_overlap, embedding_tag()),
                )
                return _row(cur.fetchone())
        except psycopg.errors.ForeignKeyViolation as exc:
            # A token can outlive its account (deleted users keep a valid token until it expires).
            raise OwnerRequired("This account no longer exists.") from exc

    def set_chunk_count(self, document_id: str, count: int) -> None:
        with owner_cursor() as cur:
            cur.execute(
                "update public.documents set chunk_count = %s, status = 'ready'"
                " where id = %s and owner_id = %s",
                (count, document_id, current_owner()),
            )

    def get_document(self, document_id: str) -> dict | None:
        try:
            document_id = str(uuid.UUID(document_id))
        except ValueError:
            return None
        with owner_cursor() as cur:
            cur.execute(f"select {_COLUMNS} from public.documents where id = %s and owner_id = %s",
                        (document_id, current_owner()))
            row = cur.fetchone()
        return _row(row) if row else None

    def list_documents(self) -> list[dict]:
        with owner_cursor() as cur:
            cur.execute(f"select {_COLUMNS} from public.documents where owner_id = %s"
                        " order by created_at desc, id", (current_owner(),))
            return [_row(r) for r in cur.fetchall()]

    def delete_document(self, document_id: str) -> bool:
        """Delete the row (its chunks cascade) and the stored file."""
        try:
            document_id = str(uuid.UUID(document_id))
        except ValueError:
            return False
        owner = current_owner()
        with owner_cursor() as cur:
            cur.execute("delete from public.documents where id = %s and owner_id = %s",
                        (document_id, owner))
            deleted = cur.rowcount > 0
        if deleted:
            _disk().delete_prefix(f"{owner}/{document_id}")
        return deleted
