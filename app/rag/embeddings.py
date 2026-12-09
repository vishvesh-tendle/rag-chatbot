"""Embeddings (notebook 04). Documents and queries always use the same model."""
import numpy as np
from langchain_core.documents import Document

from app.llm import client


def embed_chunks(chunks: list[Document]) -> list[list[float]]:
    return client.get_embedding_model().embed_documents([c.page_content for c in chunks])


def embed_query(text: str) -> list[float]:
    return client.get_embedding_model().embed_query(text)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    va, vb = np.array(a), np.array(b)
    return float(np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb)))
