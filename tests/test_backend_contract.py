"""Behaviour every storage backend must have.

Runs against the `local` backend (SQLite + files + Chroma) and the `postgres` backend
(pgvector). The Postgres runs are skipped unless TEST_ADMIN_DATABASE_URL is set (see conftest).
Postgres stores 1536-dimension vectors, so the tests' small vectors are zero-padded, which
leaves cosine similarity unchanged.
"""
import math
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

from app.database import backends

from .conftest import PaddedVectors


@pytest.fixture
def backend(storage_backend):
    vectors = backends.vectors()
    if storage_backend == "postgres":
        vectors = PaddedVectors(vectors)
    b = SimpleNamespace(name=storage_backend, docs=backends.documents(), files=backends.files(), vectors=vectors)
    b.docs.init_db()
    return b


def _unit(*xs):
    n = math.sqrt(sum(x * x for x in xs))
    return [x / n for x in xs]


def _add_doc(b, filename="a.txt", data=b"hello"):
    doc_id = b.docs.new_document_id()
    path = b.files.save_file(doc_id, filename, data)
    return doc_id, b.docs.create_document(doc_id, filename, path, "txt", 500, 50)


def _chunk(text, source, **meta):
    return Document(page_content=text, metadata={"source": source, **meta})


# ---- documents and files --------------------------------------------------------------

def test_create_get_and_list_documents_newest_first(backend):
    first, _ = _add_doc(backend, "first.txt")
    second, _ = _add_doc(backend, "second.txt")
    row = backend.docs.get_document(first)
    assert row["filename"] == "first.txt" and row["file_type"] == "txt"
    assert row["chunk_size"] == 500 and row["chunk_overlap"] == 50 and row["chunk_count"] == 0
    assert [d["id"] for d in backend.docs.list_documents()] == [second, first]


def test_set_chunk_count_is_stored(backend):
    doc_id, _ = _add_doc(backend)
    backend.docs.set_chunk_count(doc_id, 7)
    assert backend.docs.get_document(doc_id)["chunk_count"] == 7


def test_unknown_document_is_none_and_delete_reports_false(backend):
    assert backend.docs.get_document("does-not-exist") is None
    assert backend.docs.delete_document("does-not-exist") is False


def test_file_round_trip_and_delete_removes_the_file(backend):
    doc_id, row = _add_doc(backend, "notes.txt", b"original bytes")
    assert backend.files.read_file(row["storage_path"]) == b"original bytes"
    assert backend.docs.delete_document(doc_id) is True
    assert backend.docs.get_document(doc_id) is None
    with pytest.raises(Exception):
        backend.files.read_file(row["storage_path"])


def test_directory_parts_of_a_filename_are_discarded(backend):
    doc_id, row = _add_doc(backend, "../../evil.txt", b"x")
    assert row["filename"] == "evil.txt"
    assert ".." not in row["storage_path"]
    assert backend.files.read_file(row["storage_path"]) == b"x"


# ---- vectors ---------------------------------------------------------------------------

def test_search_orders_by_cosine_similarity_and_reports_one_minus_distance(backend):
    doc_id, _ = _add_doc(backend)
    chunks = [_chunk("near", "a.txt"), _chunk("middle", "a.txt"), _chunk("far", "a.txt")]
    vectors = [_unit(1, 0.1), _unit(1, 1), _unit(0, 1)]
    assert backend.vectors.insert_chunks(doc_id, chunks, vectors) == 3

    hits = backend.vectors.search(_unit(1, 0), k=3)
    assert [h["content"] for h in hits] == ["near", "middle", "far"]
    for hit, vec in zip(hits, vectors):
        expected = sum(a * b for a, b in zip(_unit(1, 0), vec))  # cosine of unit vectors
        assert hit["similarity"] == pytest.approx(expected, abs=1e-4)
    assert hits[0]["document_id"] == doc_id and hits[0]["metadata"]["source"] == "a.txt"


def test_k_limits_results_and_empty_store_returns_nothing(backend):
    assert backend.vectors.search(_unit(1, 0), k=3) == []
    doc_id, _ = _add_doc(backend)
    backend.vectors.insert_chunks(doc_id, [_chunk(str(i), "a.txt") for i in range(5)],
                                  [_unit(1, i + 1) for i in range(5)])
    assert len(backend.vectors.search(_unit(1, 0), k=2)) == 2
    assert len(backend.vectors.search(_unit(1, 0), k=50)) == 5


def test_metadata_filter_is_an_equality_match(backend):
    doc_id, _ = _add_doc(backend)
    chunks = [_chunk("p1", "a.txt", page=1), _chunk("p2", "a.txt", page=2), _chunk("other", "b.txt")]
    backend.vectors.insert_chunks(doc_id, chunks, [_unit(1, 0.1), _unit(1, 0.2), _unit(1, 0.3)])
    by_source = backend.vectors.search(_unit(1, 0), k=10, filter={"source": "a.txt"})
    assert {h["content"] for h in by_source} == {"p1", "p2"}
    by_page = backend.vectors.search(_unit(1, 0), k=10, filter={"page": 2})
    assert [h["content"] for h in by_page] == ["p2"]
    assert backend.vectors.search(_unit(1, 0), k=10, filter={"source": "missing.txt"}) == []


def test_delete_document_chunks_touches_only_that_document(backend):
    d1, _ = _add_doc(backend, "one.txt")
    d2, _ = _add_doc(backend, "two.txt")
    backend.vectors.insert_chunks(d1, [_chunk("x", "one.txt"), _chunk("y", "one.txt")], [_unit(1, 0.1), _unit(1, 0.2)])
    backend.vectors.insert_chunks(d2, [_chunk("z", "two.txt")], [_unit(1, 0.3)])
    assert backend.vectors.count() == 3
    backend.vectors.delete_document_chunks(d1)
    assert backend.vectors.count() == 1
    assert [h["content"] for h in backend.vectors.search(_unit(1, 0), k=5)] == ["z"]


def test_reset_collection_empties_the_index(backend):
    doc_id, _ = _add_doc(backend)
    backend.vectors.insert_chunks(doc_id, [_chunk("x", "a.txt")], [_unit(1, 0)])
    backend.vectors.reset_collection()
    assert backend.vectors.count() == 0
    assert backend.vectors.search(_unit(1, 0), k=3) == []


def test_unavailable_backend_raises_a_clear_error(monkeypatch):
    from app.config import get_settings
    from app.database.errors import BackendNotAvailable

    monkeypatch.setenv("STORAGE_BACKEND", "supabase")
    get_settings.cache_clear()
    with pytest.raises(BackendNotAvailable, match="Phase 3"):
        backends.documents()
