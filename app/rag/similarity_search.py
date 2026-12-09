"""Similarity search with Top-K and a threshold, plus Hit Rate@K (notebook 05)."""
from app.config import get_settings
from app.models.chunk import RetrievedChunk
from app.rag.vector_search import vector_search


def retrieve(query: str, k: int | None = None, threshold: float | None = None,
             filter: dict | None = None) -> list[RetrievedChunk]:
    s = get_settings()
    k = k or s.top_k
    threshold = s.similarity_threshold if threshold is None else threshold

    # Fetch extra candidates, then drop near-duplicates caused by chunk overlap
    # (notebook 03, section 19) before cutting to k.
    candidates = vector_search(query, k=k * 2, threshold=threshold, filter=filter)
    seen: set[str] = set()
    unique: list[RetrievedChunk] = []
    for c in candidates:
        key = c.content[:120]
        if key not in seen:
            seen.add(key)
            unique.append(c)
    return unique[:k]


def hit_rate_at_k(test_cases: list[dict], k: int) -> float:
    """test_cases: [{"question": ..., "expected_source": ...}]. Share of questions whose
    expected source appears in the top k results."""
    if not test_cases:
        return 0.0
    hits = 0
    for case in test_cases:
        sources = [r.metadata.get("source") for r in retrieve(case["question"], k=k, threshold=-1.0)]
        hits += case["expected_source"] in sources
    return hits / len(test_cases)
