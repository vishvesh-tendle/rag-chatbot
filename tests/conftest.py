"""Shared fixtures.

Tests never download a model or call an LLM: embeddings are a deterministic bag-of-words
hash and the chat model is a stub that echoes the retrieved context. That checks the
plumbing (loading, chunking, storage, retrieval, API). It does NOT measure how good
all-MiniLM-L6-v2 is on your documents; see test_embeddings.py for the opt-in real-model test.
"""
import re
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


@pytest.fixture
def indexed_samples():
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
