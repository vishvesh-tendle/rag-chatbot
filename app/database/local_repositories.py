"""Local backend: document registry (SQLite) and original-file storage (data/uploads)."""
import shutil
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from app.config import get_settings

_SCHEMA = """
create table if not exists documents (
    id            text primary key,
    filename      text not null,
    storage_path  text not null,
    file_type     text not null,
    chunk_count   integer not null default 0,
    chunk_size    integer,
    chunk_overlap integer,
    created_at    text not null
)
"""


def _connect() -> sqlite3.Connection:
    s = get_settings()
    s.data_dir.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(s.db_path)
    conn.row_factory = sqlite3.Row
    conn.execute(_SCHEMA)
    return conn


def init_db() -> None:
    get_settings().uploads_dir.mkdir(parents=True, exist_ok=True)
    with closing(_connect()):
        pass


# ---- files ----------------------------------------------------------------------------

def save_file(document_id: str, filename: str, data: bytes) -> str:
    """Store the original upload. Returns the path relative to data_dir."""
    safe_name = Path(filename).name or "upload"  # strips any directory parts
    folder = get_settings().uploads_dir / document_id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / safe_name).write_bytes(data)
    return str((Path("uploads") / document_id / safe_name).as_posix())


def read_file(storage_path: str) -> bytes:
    return (get_settings().data_dir / storage_path).read_bytes()


# ---- document rows ---------------------------------------------------------------------

def new_document_id() -> str:
    return uuid.uuid4().hex


def create_document(document_id: str, filename: str, storage_path: str, file_type: str,
                    chunk_size: int | None, chunk_overlap: int | None) -> dict:
    row = {
        "id": document_id,
        "filename": Path(filename).name,
        "storage_path": storage_path,
        "file_type": file_type,
        "chunk_count": 0,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    with closing(_connect()) as conn, conn:
        conn.execute(
            "insert into documents values (:id,:filename,:storage_path,:file_type,"
            ":chunk_count,:chunk_size,:chunk_overlap,:created_at)",
            row,
        )
    return row


def set_chunk_count(document_id: str, count: int) -> None:
    with closing(_connect()) as conn, conn:
        conn.execute("update documents set chunk_count=? where id=?", (count, document_id))


def get_document(document_id: str) -> dict | None:
    with closing(_connect()) as conn:
        row = conn.execute("select * from documents where id=?", (document_id,)).fetchone()
    return dict(row) if row else None


def list_documents() -> list[dict]:
    with closing(_connect()) as conn:
        rows = conn.execute("select * from documents order by created_at desc, rowid desc").fetchall()
    return [dict(r) for r in rows]


def delete_document(document_id: str) -> bool:
    """Remove the row and the stored file. Chunks are removed by the caller (vector_store)."""
    with closing(_connect()) as conn, conn:
        cur = conn.execute("delete from documents where id=?", (document_id,))
    shutil.rmtree(get_settings().uploads_dir / document_id, ignore_errors=True)
    return cur.rowcount > 0
