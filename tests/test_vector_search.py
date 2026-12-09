import pytest

from app.database import repositories, vector_store
from app.rag.similarity_search import hit_rate_at_k, retrieve
from app.services.ingestion_service import reindex_all, remove_document

# Questions share wording with the samples because the test embeddings are lexical.
CASES = [
    {"question": "How many days of paid annual leave do employees get?", "expected_source": "leave_policy.txt"},
    {"question": "How many days per week can employees work remotely?", "expected_source": "remote_work_policy.txt"},
    {"question": "What is the annual learning budget?", "expected_source": "learning_policy.txt"},
    {"question": "Who must a suspected security incident be reported to?", "expected_source": "security_policy.txt"},
    {"question": "Can hotel costs be reimbursed during approved company travel?", "expected_source": "travel_policy.txt"},
]


def test_hit_rate_at_3_is_high(indexed_samples):
    assert hit_rate_at_k(CASES, k=3) >= 0.8


def test_top_1_is_the_expected_document_for_a_clear_question(indexed_samples):
    top = retrieve("How many days of paid annual leave do employees get?", k=1)
    assert top[0].metadata["source"] == "leave_policy.txt"
    assert 0 < top[0].similarity <= 1


def test_results_are_sorted_by_similarity(indexed_samples):
    results = retrieve("annual leave days", k=5, threshold=-1.0)
    sims = [r.similarity for r in results]
    assert sims == sorted(sims, reverse=True)


def test_threshold_filters_weak_matches(indexed_samples):
    assert retrieve("How many days of annual leave?", k=3, threshold=0.99) == []
    assert retrieve("How many days of annual leave?", k=3, threshold=0.0)


def test_metadata_filter_restricts_results(indexed_samples):
    results = retrieve("employees policy", k=5, threshold=-1.0, filter={"source": "travel_policy.txt"})
    assert results and {r.metadata["source"] for r in results} == {"travel_policy.txt"}


def test_empty_index_returns_nothing():
    repositories.init_db()
    assert retrieve("anything at all") == []


def test_deleting_a_document_removes_its_chunks(indexed_samples):
    before = vector_store.count()
    target = indexed_samples[0]
    assert remove_document(target.document_id)
    assert vector_store.count() == before - target.chunks_created
    assert all(d["id"] != target.document_id for d in repositories.list_documents())


def test_changing_embedding_model_is_detected_and_reindex_repairs_it(indexed_samples, monkeypatch):
    from app.config import get_settings

    monkeypatch.setenv("EMBEDDING_MODEL", "another-model")
    get_settings.cache_clear()

    with pytest.raises(vector_store.EmbeddingModelMismatch):
        retrieve("annual leave")

    result = reindex_all()
    assert result["failed"] == [] and result["reindexed"] == len(indexed_samples)
    assert retrieve("How many days of paid annual leave do employees get?", k=1)
