"""Local backend: vector operations on a Chroma collection (the FAISS / pgvector part of notebook 05).

The collection records which embedding model built it. Mixing models silently breaks
retrieval (notebook 04, mistake 6), so a mismatch raises a clear error instead.
"""
from langchain_core.documents import Document

from app.config import get_settings
from app.database.chroma_client import get_chroma
from app.database.errors import EmbeddingModelMismatch

COLLECTION = "document_chunks"
BATCH = 500


def _model_tag() -> str:
    s = get_settings()
    return f"{s.embedding_provider}:{s.embedding_model}"


def get_collection(check: bool = True):
    col = get_chroma().get_or_create_collection(
        COLLECTION,
        metadata={"hnsw:space": "cosine", "embedding_model": _model_tag()},
    )
    built_with = (col.metadata or {}).get("embedding_model")
    if check and built_with and built_with != _model_tag() and col.count() > 0:
        raise EmbeddingModelMismatch(
            f"The index was built with '{built_with}' but the app is configured for "
            f"'{_model_tag()}'. Run `python -m scripts.create_embeddings` to rebuild the "
            "index with the new model."
        )
    return col


def insert_chunks(document_id: str, chunks: list[Document], vectors: list[list[float]]) -> int:
    col = get_collection()
    ids = [f"{document_id}:{i}" for i in range(len(chunks))]
    texts = [c.page_content for c in chunks]
    metas = [{**c.metadata, "document_id": document_id} for c in chunks]
    for start in range(0, len(ids), BATCH):
        end = start + BATCH
        col.add(
            ids=ids[start:end],
            documents=texts[start:end],
            metadatas=metas[start:end],
            embeddings=vectors[start:end],
        )
    return len(ids)


def search(query_vector: list[float], k: int, filter: dict | None = None) -> list[dict]:
    """Nearest chunks by cosine distance. `similarity` = 1 - distance (higher is better)."""
    col = get_collection()
    total = col.count()
    if total == 0:
        return []
    res = col.query(
        query_embeddings=[query_vector],
        n_results=min(k, total),
        where=filter or None,
        include=["documents", "metadatas", "distances"],
    )
    rows = []
    for id_, doc, meta, dist in zip(
        res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        rows.append(
            {
                "id": id_,
                "document_id": meta.get("document_id", ""),
                "content": doc,
                "metadata": meta,
                "similarity": 1.0 - float(dist),
            }
        )
    return rows


def delete_document_chunks(document_id: str) -> None:
    get_collection(check=False).delete(where={"document_id": document_id})


def reset_collection() -> None:
    """Drop the whole index (used when re-embedding with a different model)."""
    client = get_chroma()
    try:
        client.delete_collection(COLLECTION)
    except Exception:  # collection did not exist yet
        pass


def count() -> int:
    return get_collection(check=False).count()
