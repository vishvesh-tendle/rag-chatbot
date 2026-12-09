"""Vector indexing and raw vector search (notebook 05)."""
from langchain_core.documents import Document

from app.database import vector_store
from app.models.chunk import RetrievedChunk
from app.rag.embeddings import embed_chunks, embed_query


def index_chunks(document_id: str, chunks: list[Document]) -> int:
    """Embed chunks and store them. Returns how many were stored."""
    if not chunks:
        return 0
    vectors = embed_chunks(chunks)
    return vector_store.insert_chunks(document_id, chunks, vectors)


def vector_search(query: str, k: int, threshold: float = -1.0,
                  filter: dict | None = None) -> list[RetrievedChunk]:
    """Top-k nearest chunks whose cosine similarity is at least `threshold`."""
    rows = vector_store.search(embed_query(query), k, filter)
    return [RetrievedChunk(**r) for r in rows if r["similarity"] >= threshold]
