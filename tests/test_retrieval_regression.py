"""Retrieval regression set over the six sample documents.

These pin today's behaviour so that moving storage to Postgres cannot silently change what
is retrieved. The embeddings are the lexical test hash (see conftest), so questions reuse the
documents' wording; this guards the plumbing, not the quality of a real embedding model.
"""
import pytest

from app.llm.prompts import NO_ANSWER
from app.rag.rag_pipeline import answer
from app.rag.similarity_search import hit_rate_at_k, retrieve

CASES = [
    ("How many days of paid annual leave do full-time employees receive?", "leave_policy.txt"),
    ("How far in advance should annual leave requests be submitted?", "leave_policy.txt"),
    ("How many days per week may employees work remotely?", "remote_work_policy.txt"),
    ("Who must approve remote working days?", "remote_work_policy.txt"),
    ("Within how many days should business expenses be submitted?", "expense_policy.txt"),
    ("What must an expense claim include?", "expense_policy.txt"),
    ("Can hotel costs be reimbursed during approved company travel?", "travel_policy.txt"),
    ("Should travel bookings follow the approved booking process?", "travel_policy.txt"),
    ("Can passwords be shared with other employees?", "security_policy.txt"),
    ("Who must suspected security incidents be reported to?", "security_policy.txt"),
    ("What is the annual learning budget for employees?", "learning_policy.txt"),
    ("Can the learning budget pay for certifications and technical books?", "learning_policy.txt"),
]


@pytest.mark.parametrize("question,source", CASES)
def test_top_result_is_the_expected_document(indexed_samples, question, source):
    top = retrieve(question, k=1)
    assert top and top[0].metadata["source"] == source


def test_hit_rate_at_3_is_perfect_on_the_regression_set(indexed_samples):
    cases = [{"question": q, "expected_source": s} for q, s in CASES]
    assert hit_rate_at_k(cases, k=3) == 1.0


def test_known_facts_reach_the_model_in_the_context(indexed_samples):
    # The stub model echoes its context, so this checks the right text was injected.
    assert "24 days" in answer("How many days of paid annual leave do full-time employees receive?").answer
    assert "1000 euros" in answer("What is the annual learning budget for employees?").answer
    assert "thirty days" in answer("Within how many days should business expenses be submitted?").answer


def test_chunking_of_the_sample_set_is_stable(indexed_samples):
    # Each sample is short, so with 500/50 chunking every file is exactly one chunk.
    assert [r.chunks_created for r in indexed_samples] == [1] * 6


def test_an_unrelated_question_is_answered_with_dont_know_at_a_sensible_threshold(indexed_samples):
    res = answer("What is the capital of France?", threshold=0.5)
    assert res.answer == NO_ANSWER and res.sources == []
