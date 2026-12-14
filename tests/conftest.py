"""Shared fixtures.

Tests never download a model or call an LLM: embeddings are a deterministic bag-of-words
hash and the chat model is a stub that echoes the retrieved context. That checks the
plumbing (loading, chunking, storage, retrieval, API). It does NOT measure how good
all-MiniLM-L6-v2 is on your documents; see test_embeddings.py for the opt-in real-model test.
"""
import os
import re
import uuid
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from langchain_core.embeddings import Embeddings

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "sample"
DIM = 512


class HashEmbeddings(Embeddings):
    """Words are hashed into a fixed-size vector; texts sharing words are close."""

    def _vec(self, text: str) -> list[float]:
        v = np.zeros(DIM)
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            if len(word) < 3:
                continue
            word = word[:-1] if word.endswith("s") else word
            v[zlib.crc32(word.encode()) % DIM] += 1.0
        norm = np.linalg.norm(v)
        return (v / norm if norm else v).tolist()

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class FakeChat:
    """Echoes the first retrieved source so tests can see which context reached the LLM."""

    def invoke(self, prompt_value):
        text = prompt_value.to_string()
        context = text.split("CONTEXT:", 1)[-1].split("QUESTION:", 1)[0].strip()
        return SimpleNamespace(content=f"FAKE-LLM ANSWER from: {context}")


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    """Fresh data dir and settings for every test, with fake models patched in."""
    from app.config import get_settings
    from app.database.chroma_client import get_chroma
    from app.llm import client

    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("LLM_BASE_URL", "")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "huggingface")
    monkeypatch.setenv("EMBEDDING_MODEL", "test-hash-embeddings")
    monkeypatch.setenv("CHUNK_SIZE", "500")
    monkeypatch.setenv("CHUNK_OVERLAP", "50")
    monkeypatch.setenv("TOP_K", "3")
    monkeypatch.setenv("SIMILARITY_THRESHOLD", "0.0")
    monkeypatch.setenv("MAX_UPLOAD_MB", "20")

    get_settings.cache_clear()
    get_chroma.cache_clear()

    fake_embeddings = HashEmbeddings()
    monkeypatch.setattr(client, "get_embedding_model", lambda: fake_embeddings)
    monkeypatch.setattr(client, "get_chat_model", lambda: FakeChat())

    yield

    get_settings.cache_clear()
    get_chroma.cache_clear()


# ---- storage backends ---------------------------------------------------------------------
# Tests that use `storage_backend` (directly or through `indexed_samples`) run once per backend.
# The Postgres runs need a database; without TEST_ADMIN_DATABASE_URL they are skipped.
#   TEST_ADMIN_DATABASE_URL=postgresql://postgres:postgres@localhost:5432/postgres
# A throwaway database is created from supabase/migrations, used, and dropped.

PG_DIMENSIONS = 1536  # the pgvector column size


def pad_to_column(vec):
    """Zero-pad a vector to the Postgres column size. Cosine similarity is unchanged, so the
    ranking and scores equal those of the unpadded vector."""
    return list(vec) + [0.0] * (PG_DIMENSIONS - len(vec))


class PaddedEmbeddings(Embeddings):
    def __init__(self, inner):
        self.inner = inner

    def embed_documents(self, texts):
        return [pad_to_column(v) for v in self.inner.embed_documents(texts)]

    def embed_query(self, text):
        return pad_to_column(self.inner.embed_query(text))


class PaddedVectors:
    """Wraps a vector store so tests written with small vectors run against 1536 columns."""

    def __init__(self, inner):
        self._inner = inner

    def insert_chunks(self, document_id, chunks, vectors):
        return self._inner.insert_chunks(document_id, chunks, [pad_to_column(v) for v in vectors])

    def search(self, query_vector, k, filter=None):
        return self._inner.search(pad_to_column(query_vector), k, filter)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def _admin_url():
    url = os.environ.get("TEST_ADMIN_DATABASE_URL")
    if not url:
        pytest.skip("set TEST_ADMIN_DATABASE_URL to run the Postgres tests")
    pytest.importorskip("psycopg")
    return url


def _swap_database(url: str, name: str) -> str:
    from psycopg.conninfo import conninfo_to_dict, make_conninfo

    return make_conninfo(url, **{**conninfo_to_dict(url), "dbname": name})


@pytest.fixture(scope="session")
def make_database():
    """Factory: returns the admin URL of a new empty database; all are dropped at the end."""
    admin = _admin_url()  # skips the tests first when there is no database or driver
    import psycopg

    created = []

    def factory() -> str:
        name = f"rag_test_{uuid.uuid4().hex[:10]}"
        with psycopg.connect(admin, autocommit=True) as conn:
            conn.execute(f'create database "{name}"')
        created.append(name)
        return _swap_database(admin, name)

    yield factory

    from app.database.pg import close_pools

    close_pools()
    with psycopg.connect(admin, autocommit=True) as conn:
        for name in created:
            conn.execute(f'drop database if exists "{name}" with (force)')


@pytest.fixture(scope="session")
def pg_server(make_database):
    """A migrated database plus the connection string of the limited rag_api role."""
    from psycopg.conninfo import conninfo_to_dict, make_conninfo

    from scripts import db_migrate

    admin = make_database()
    os.environ["RAG_API_TEST_PASSWORD"] = "rag-api-test-password"
    db_migrate.run(admin, local_stubs=True, api_password_env="RAG_API_TEST_PASSWORD", out=lambda *_: None)
    parts = conninfo_to_dict(admin)
    api = make_conninfo(admin, user="rag_api", password="rag-api-test-password")
    return {"admin": admin, "api": api, "host": parts.get("host")}


@pytest.fixture
def pg_user(pg_server):
    """A new user (as Supabase Auth would create one), removed with all their data afterwards."""
    import psycopg

    user_id = str(uuid.uuid4())
    with psycopg.connect(pg_server["admin"], autocommit=True) as conn:
        conn.execute("insert into auth.users (id, email) values (%s, %s)", (user_id, f"{user_id}@example.test"))
    yield user_id
    with psycopg.connect(pg_server["admin"], autocommit=True) as conn:
        conn.execute("delete from auth.users where id = %s", (user_id,))


@pytest.fixture(params=["local", "postgres"])
def storage_backend(request, monkeypatch):
    """Selects the backend for the test and returns its name."""
    from app.config import get_settings

    if request.param == "local":
        yield "local"
        return

    pg_server = request.getfixturevalue("pg_server")
    user = request.getfixturevalue("pg_user")
    from app.database.owner import as_owner
    from app.llm import client

    monkeypatch.setenv("STORAGE_BACKEND", "postgres")
    monkeypatch.setenv("DATABASE_URL", pg_server["api"])
    get_settings.cache_clear()
    monkeypatch.setattr(client, "get_embedding_model", lambda: PaddedEmbeddings(HashEmbeddings()))
    with as_owner(user):
        yield "postgres"


@pytest.fixture
def indexed_samples(storage_backend):
    """Index every file in data/sample and return their upload responses."""
    from app.database.repositories import init_db
    from app.services.ingestion_service import ingest_file

    init_db()
    return [ingest_file(p.read_bytes(), p.name) for p in sorted(SAMPLE_DIR.glob("*.txt"))]


# ---- tiny file builders used by the loader and API tests ---------------------------------

def make_pdf(pages: list[str]) -> bytes:
    """Build a minimal valid PDF with one line of text per page."""
    n = len(pages)
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(n))
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {n} >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, text in enumerate(pages):
        objects.append(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Contents {5 + 2 * i} 0 R /Resources << /Font << /F1 3 0 R >> >> >>"
        )
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET"
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")

    out = b"%PDF-1.4\n"
    offsets = []
    for i, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{obj}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()
    return out


def make_docx(paragraphs: list[str]) -> bytes:
    import io

    from docx import Document

    doc = Document()
    for p in paragraphs:
        doc.add_paragraph(p)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


# ---- sign-in -------------------------------------------------------------------------------

class Signer:
    """Issues tokens the way Supabase Auth would, from a throwaway key pair."""

    SUPABASE_URL = "https://test-project.supabase.co"

    def __init__(self):
        import jwt
        from cryptography.hazmat.primitives.asymmetric import ec

        self.jwt = jwt
        self.private_key = ec.generate_private_key(ec.SECP256R1())
        self.kid = "test-key-1"
        jwk = jwt.algorithms.ECAlgorithm.to_jwk(self.private_key.public_key(), as_dict=True)
        self.jwk = {**jwk, "kid": self.kid, "alg": "ES256", "use": "sig"}
        self.jwks = {"keys": [self.jwk]}
        self.fetches = 0

    def fetch(self, url):
        self.fetches += 1
        return self.jwks

    def claims(self, user_id=None, **overrides):
        import time

        now = int(time.time())
        base = {"sub": user_id or str(uuid.uuid4()), "aud": "authenticated", "role": "authenticated",
                "iss": f"{self.SUPABASE_URL}/auth/v1", "iat": now, "exp": now + 3600,
                "email": "someone@example.test"}
        base.update(overrides)
        return {k: v for k, v in base.items() if v is not None}

    def make(self, claims=None, key=None, alg="ES256", headers=None):
        hdr = {"kid": self.kid, **(headers or {})}
        return self.jwt.encode(claims if claims is not None else self.claims(), key or self.private_key,
                               algorithm=alg, headers=hdr)

    def token(self, user_id=None, **overrides):
        return self.make(self.claims(user_id, **overrides))

    def header(self, user_id=None, **overrides):
        return {"Authorization": f"Bearer {self.token(user_id, **overrides)}"}


@pytest.fixture
def signer(monkeypatch):
    pytest.importorskip("jwt")
    pytest.importorskip("cryptography")
    from app.config import get_settings
    from app.security import jwt_auth

    s = Signer()
    monkeypatch.setenv("SUPABASE_URL", Signer.SUPABASE_URL)
    monkeypatch.setattr(jwt_auth, "fetch_jwks", s.fetch)
    jwt_auth.reset_key_cache()
    get_settings.cache_clear()
    return s
