"""Postgres-only behaviour: per-user isolation, least privilege, filter and input safety.

Needs a database (TEST_ADMIN_DATABASE_URL); skipped otherwise. See conftest.
"""
import uuid

import pytest
from langchain_core.documents import Document

from app.config import get_settings
from app.database import backends
from app.database.errors import (BackendNotAvailable, EmbeddingModelMismatch, InvalidFilter,
                                 OwnerRequired)
from app.database.owner import as_owner

from .conftest import pad_to_column

pytest.importorskip("psycopg")
import psycopg  # noqa: E402


@pytest.fixture(autouse=True)
def use_postgres(pg_server, monkeypatch):
    monkeypatch.setenv("STORAGE_BACKEND", "postgres")
    monkeypatch.setenv("DATABASE_URL", pg_server["api"])
    get_settings.cache_clear()


@pytest.fixture
def second_user(pg_server):
    user_id = str(uuid.uuid4())
    with psycopg.connect(pg_server["admin"], autocommit=True) as conn:
        conn.execute("insert into auth.users (id, email) values (%s, %s)", (user_id, f"{user_id}@example.test"))
    yield user_id
    with psycopg.connect(pg_server["admin"], autocommit=True) as conn:
        conn.execute("delete from auth.users where id = %s", (user_id,))


def vec(*xs):
    return pad_to_column(list(xs))


def add_doc(name="a.txt", data=b"hello"):
    docs, files = backends.documents(), backends.files()
    doc_id = docs.new_document_id()
    path = files.save_file(doc_id, name, data)
    docs.create_document(doc_id, name, path, "txt", 500, 50)
    return doc_id, path


def add_chunks(doc_id, texts=("alpha",), source="a.txt"):
    chunks = [Document(page_content=t, metadata={"source": source}) for t in texts]
    return backends.vectors().insert_chunks(doc_id, chunks, [vec(1, 0.1 * (i + 1)) for i in range(len(chunks))])


# ---- isolation between users ----------------------------------------------------------

def test_one_user_cannot_see_or_change_another_users_data(pg_user, second_user):
    with as_owner(pg_user):
        doc_id, path = add_doc("secret.txt", b"private")
        add_chunks(doc_id, ["secret text"], "secret.txt")

    with as_owner(second_user):
        assert backends.documents().list_documents() == []
        assert backends.documents().get_document(doc_id) is None
        assert backends.vectors().count() == 0
        assert backends.vectors().search(vec(1, 0), k=10) == []
        assert backends.documents().delete_document(doc_id) is False
        backends.vectors().delete_document_chunks(doc_id)  # silently affects nothing
        backends.vectors().reset_collection()
        with pytest.raises(PermissionError):
            backends.files().read_file(path)

    with as_owner(pg_user):  # nothing of the first user's was touched
        assert backends.documents().get_document(doc_id) is not None
        assert backends.vectors().count() == 1
        assert backends.files().read_file(path) == b"private"


def test_a_chunk_cannot_be_attached_to_someone_elses_document(pg_user, second_user):
    with as_owner(pg_user):
        doc_id, _ = add_doc()
    with as_owner(second_user):
        with pytest.raises(psycopg.errors.ForeignKeyViolation):
            add_chunks(doc_id)
    with as_owner(pg_user):
        assert backends.vectors().count() == 0


def test_reset_collection_only_clears_the_current_users_chunks(pg_user, second_user):
    with as_owner(pg_user):
        mine, _ = add_doc()
        add_chunks(mine)
    with as_owner(second_user):
        theirs, _ = add_doc()
        add_chunks(theirs)
        backends.vectors().reset_collection()
        assert backends.vectors().count() == 0
    with as_owner(pg_user):
        assert backends.vectors().count() == 1


def test_calls_without_a_user_are_refused(pg_user):
    with pytest.raises(OwnerRequired):
        backends.documents().list_documents()
    with pytest.raises(OwnerRequired):
        backends.vectors().search(vec(1, 0), k=1)


def test_the_user_id_does_not_leak_to_the_next_use_of_a_pooled_connection(pg_user, monkeypatch):
    from app.database.pg import get_pool

    monkeypatch.setenv("DB_POOL_MAX", "1")  # force the same connection to be reused
    get_settings.cache_clear()
    with as_owner(pg_user):
        doc_id, _ = add_doc()
        add_chunks(doc_id)
    with get_pool().connection() as conn:  # no user set: row level security shows nothing
        assert conn.execute("select count(*) as n from public.chunks").fetchone()["n"] == 0
        assert conn.execute("select count(*) as n from public.documents").fetchone()["n"] == 0


# ---- least privilege -------------------------------------------------------------------

@pytest.mark.parametrize("statement", [
    "drop table public.chunks",
    "truncate public.chunks",
    "create table public.evil (id int)",
    "alter table public.documents add column x int",
    "create role evil",
])
def test_the_api_role_cannot_change_the_schema(pg_server, statement):
    with psycopg.connect(pg_server["api"], autocommit=True) as conn:
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute(statement)


# ---- inputs ------------------------------------------------------------------------------

def test_filter_keys_and_values_are_validated(pg_user):
    with as_owner(pg_user):
        doc_id, _ = add_doc()
        add_chunks(doc_id)
        v = backends.vectors()
        with pytest.raises(InvalidFilter):
            v.search(vec(1, 0), k=3, filter={"password": "x"})
        with pytest.raises(InvalidFilter):
            v.search(vec(1, 0), k=3, filter={"source": ["a.txt", "b.txt"]})
        with pytest.raises(InvalidFilter):
            v.search(vec(1, 0), k=3, filter={"source": {"$ne": "x"}})


def test_filter_values_are_data_not_sql(pg_user, pg_server):
    with as_owner(pg_user):
        doc_id, _ = add_doc()
        add_chunks(doc_id)
        hits = backends.vectors().search(vec(1, 0), k=3, filter={"source": "x'; drop table public.chunks; --"})
        assert hits == []
        assert backends.vectors().count() == 1  # the table is still there and still holds the chunk


def test_a_vector_of_the_wrong_size_is_rejected_with_a_clear_message(pg_user):
    with as_owner(pg_user):
        doc_id, _ = add_doc()
        with pytest.raises(EmbeddingModelMismatch, match="1536"):
            backends.vectors().insert_chunks(doc_id, [Document(page_content="x", metadata={})], [[0.1] * 384])
        with pytest.raises(EmbeddingModelMismatch, match="1536"):
            backends.vectors().search([0.1] * 384, k=1)


def test_search_refuses_to_mix_embedding_models(pg_user, monkeypatch):
    with as_owner(pg_user):
        doc_id, _ = add_doc()
        add_chunks(doc_id)
        monkeypatch.setenv("EMBEDDING_MODEL", "some-other-model")
        get_settings.cache_clear()
        with pytest.raises(EmbeddingModelMismatch, match="some-other-model"):
            backends.vectors().search(vec(1, 0), k=1)
        # Re-embedding path: reset marks documents for the new model and clears the guard.
        backends.vectors().reset_collection()
        other, _ = add_doc("b.txt")
        add_chunks(other, source="b.txt")
        assert len(backends.vectors().search(vec(1, 0), k=1)) == 1


def test_storage_paths_cannot_escape_the_upload_folder(pg_user):
    from app.database.file_stores import DiskFileStore

    with as_owner(pg_user):
        with pytest.raises(PermissionError):
            backends.files().read_file("someone-else/doc/file.txt")
        with pytest.raises(ValueError):
            backends.files().read_file(f"{pg_user}/../../../etc/passwd")
    with pytest.raises(ValueError):
        DiskFileStore(get_settings().uploads_dir).get("../outside.txt")


def test_malformed_ids_do_not_reach_the_database(pg_user):
    with as_owner(pg_user):
        assert backends.documents().get_document("not-a-uuid") is None
        assert backends.documents().delete_document("1; drop table documents") is False


# ---- failures ---------------------------------------------------------------------------

def test_an_unreachable_database_gives_a_clear_error_without_leaking_the_password(pg_user, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://rag_api:hunter2-secret@127.0.0.1:1/nope")
    monkeypatch.setenv("DB_CONNECT_TIMEOUT", "1")
    get_settings.cache_clear()
    with as_owner(pg_user):
        with pytest.raises(BackendNotAvailable) as err:
            backends.documents().list_documents()
    assert "hunter2-secret" not in str(err.value) and "127.0.0.1" not in str(err.value)


def test_missing_database_url_is_explained(pg_user, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "")
    get_settings.cache_clear()
    with as_owner(pg_user):
        with pytest.raises(BackendNotAvailable, match="DATABASE_URL"):
            backends.documents().list_documents()


def test_a_failed_ingest_leaves_nothing_behind(pg_user, monkeypatch):
    from app.rag import rag_pipeline
    from app.services.ingestion_service import ingest_file

    def boom(*a, **k):
        raise RuntimeError("embedding service down")

    monkeypatch.setattr("app.services.ingestion_service.index_documents", boom)
    with as_owner(pg_user):
        with pytest.raises(RuntimeError):
            ingest_file(b"some text to index", "x.txt")
        assert backends.documents().list_documents() == []
        assert backends.vectors().count() == 0


# ---- through the HTTP API ----------------------------------------------------------------

@pytest.fixture
def client():
    from fastapi.testclient import TestClient

    from app.api.main import app

    with TestClient(app) as c:
        yield c


def test_the_api_refuses_requests_that_have_no_signed_in_user(client):
    r = client.get("/documents")
    assert r.status_code == 401 and r.json() == {"detail": "Sign in required."}
    r = client.post("/chat", json={"question": "hello"})
    assert r.status_code == 401


def test_the_api_works_end_to_end_for_a_signed_in_user(client, pg_user, second_user, monkeypatch):
    from app.llm import client as llm
    from .conftest import HashEmbeddings, PaddedEmbeddings

    monkeypatch.setattr(llm, "get_embedding_model", lambda: PaddedEmbeddings(HashEmbeddings()))
    with as_owner(pg_user):
        up = client.post("/documents/upload", files={"file": ("leave.txt", b"Employees get 24 days of paid annual leave.", "text/plain")})
        assert up.status_code == 200, up.text
        doc_id = up.json()["document_id"]
        assert [d["filename"] for d in client.get("/documents").json()] == ["leave.txt"]
        chat = client.post("/chat", json={"question": "How many days of paid annual leave?", "threshold": 0.1})
        assert chat.status_code == 200 and "24 days" in chat.json()["answer"]
    with as_owner(second_user):
        assert client.get("/documents").json() == []
        assert client.delete(f"/documents/{doc_id}").status_code == 404
    with as_owner(pg_user):
        assert client.delete(f"/documents/{doc_id}").status_code == 200
        assert client.get("/documents").json() == []


def test_a_bad_filter_is_a_422_not_a_500(client, pg_user, monkeypatch):
    from app.llm import client as llm
    from .conftest import HashEmbeddings, PaddedEmbeddings

    monkeypatch.setattr(llm, "get_embedding_model", lambda: PaddedEmbeddings(HashEmbeddings()))
    with as_owner(pg_user):
        r = client.post("/chat", json={"question": "hello there", "filter": {"password": "x"}})
    assert r.status_code == 422 and "Cannot filter" in r.json()["detail"]
