import os

import pytest

from app.rag.embeddings import cosine_similarity, embed_chunks, embed_query
from langchain_core.documents import Document


def test_query_and_document_vectors_have_the_same_dimension():
    doc_vecs = embed_chunks([Document(page_content="Employees receive 24 days of annual leave.")])
    assert len(doc_vecs[0]) == len(embed_query("How much annual leave?"))


def test_similar_text_scores_higher_than_unrelated_text():
    leave = embed_query("Employees receive 24 days of annual leave.")
    similar = embed_query("How many days of annual leave do employees receive?")
    unrelated = embed_query("The database server uses PostgreSQL.")
    assert cosine_similarity(leave, similar) > cosine_similarity(leave, unrelated)


@pytest.mark.skipif(
    os.getenv("RAG_TEST_REAL_EMBEDDINGS") != "1",
    reason="Opt-in: set RAG_TEST_REAL_EMBEDDINGS=1 (downloads all-MiniLM-L6-v2 on first run)",
)
def test_real_model_understands_synonyms(monkeypatch):
    """Notebook 04, sections 12-13: related meaning beats unrelated text with the real model."""
    from app.config import get_settings
    from app.llm import client

    monkeypatch.undo()  # drop the fake model patch from the autouse fixture
    get_settings.cache_clear()
    monkeypatch.setenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    get_settings.cache_clear()
    client.get_embedding_model.cache_clear()

    leave = embed_query("Employees receive 24 days of annual leave.")
    vacation = embed_query("Workers get paid vacation every year.")
    database = embed_query("The database server uses PostgreSQL.")
    assert cosine_similarity(leave, vacation) > cosine_similarity(leave, database)
