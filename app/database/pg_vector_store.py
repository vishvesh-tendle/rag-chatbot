"""Postgres backend: chunks and vector search on pgvector.

Same behaviour as the Chroma store: similarity = 1 - cosine distance, nearest first, an
equality filter on chunk metadata, and a guard against mixing embedding models. Scoped to the
current owner, so `count()` and `reset_collection()` act on that owner's chunks only.
"""
import json
import math

from langchain_core.documents import Document
from psycopg.types.json import Jsonb

from app.database.errors import EmbeddingModelMismatch, InvalidFilter
from app.database.owner import current_owner
from app.database.pg import owner_cursor
from app.database.pg_repositories import embedding_tag

EMBEDDING_DIMENSIONS = 1536  # OpenAI text-embedding-3-small; matches the column type
MAX_K = 50                   # also enforced inside the SQL function
# Keys the document loaders and chunker put in chunk metadata. Anything else is refused so a
# caller cannot probe arbitrary JSON paths.
FILTER_KEYS = {"source", "file_type", "page", "row", "chunk_index", "chunk_id", "document_id"}


def _vector_literal(vec: list[float]) -> str:
    if len(vec) != EMBEDDING_DIMENSIONS:
        raise EmbeddingModelMismatch(
            f"The Postgres index stores {EMBEDDING_DIMENSIONS}-dimension vectors "
            f"(EMBEDDING_PROVIDER=openai, EMBEDDING_MODEL=text-embedding-3-small); "
            f"got {len(vec)}."
        )
    if not all(math.isfinite(x) for x in vec):
        raise ValueError("Embedding contains NaN or infinity.")
    return "[" + ",".join(repr(float(x)) for x in vec) + "]"


def _check_filter(flt: dict | None) -> dict:
    flt = flt or {}
    for key, value in flt.items():
        if key not in FILTER_KEYS:
            raise InvalidFilter(f"Cannot filter on '{key}'. Allowed: {sorted(FILTER_KEYS)}")
        if isinstance(value, bool) or not isinstance(value, (str, int, float)):
            raise InvalidFilter(f"Filter value for '{key}' must be a string or a number.")
    return flt


def _json(obj) -> Jsonb:
    return Jsonb(obj, dumps=lambda o: json.dumps(o, default=str))


def _check_model(cur) -> None:
    cur.execute(
        "select d.embedding_model from public.documents d"
        " where d.owner_id = %s and d.embedding_model <> %s"
        " and exists (select 1 from public.chunks c where c.document_id = d.id) limit 1",
        (current_owner(), embedding_tag()),
    )
    other = cur.fetchone()
    if other:
        raise EmbeddingModelMismatch(
            f"The index was built with '{other['embedding_model']}' but the app is configured "
            f"for '{embedding_tag()}'. Re-embed the documents with the new model."
        )


class PgVectors:
    def insert_chunks(self, document_id: str, chunks: list[Document],
                      vectors: list[list[float]]) -> int:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        owner = current_owner()
        rows = [
            (document_id, owner, i, c.page_content, _json({**c.metadata, "document_id": document_id}),
             _vector_literal(v))
            for i, (c, v) in enumerate(zip(chunks, vectors))
        ]
        with owner_cursor() as cur:
            _check_model(cur)
            cur.executemany(
                "insert into public.chunks (document_id, owner_id, chunk_index, content, metadata, embedding)"
                " values (%s, %s, %s, %s, %s, %s::extensions.vector)",
                rows,
            )
        return len(rows)

    def search(self, query_vector: list[float], k: int, filter: dict | None = None) -> list[dict]:
        owner = current_owner()  # first: a request with no signed-in user fails before anything else
        flt = _check_filter(filter)
        literal = _vector_literal(query_vector)
        with owner_cursor() as cur:
            _check_model(cur)
            cur.execute(
                "select id, document_id, content, metadata, similarity"
                " from public.match_chunks(%s, %s::extensions.vector, %s, -1.0, %s)",
                (owner, literal, max(1, min(int(k), MAX_K)), _json(flt)),
            )
            return [
                {"id": str(r["id"]), "document_id": str(r["document_id"]), "content": r["content"],
                 "metadata": r["metadata"], "similarity": float(r["similarity"])}
                for r in cur.fetchall()
            ]

    def delete_document_chunks(self, document_id: str) -> None:
        with owner_cursor() as cur:
            cur.execute("delete from public.chunks where document_id = %s and owner_id = %s",
                        (document_id, current_owner()))

    def reset_collection(self) -> None:
        """Remove this owner's chunks and mark their documents for re-embedding with the
        configured model (used by `reindex_all`)."""
        owner = current_owner()
        with owner_cursor() as cur:
            cur.execute("delete from public.chunks where owner_id = %s", (owner,))
            cur.execute(
                "update public.documents set chunk_count = 0, status = 'processing',"
                " embedding_model = %s where owner_id = %s",
                (embedding_tag(), owner),
            )

    def count(self) -> int:
        with owner_cursor() as cur:
            cur.execute("select count(*) as n from public.chunks where owner_id = %s", (current_owner(),))
            return cur.fetchone()["n"]
