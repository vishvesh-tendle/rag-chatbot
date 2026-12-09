"""Rebuild the whole vector index from the stored original files.

Run this after changing EMBEDDING_MODEL or EMBEDDING_PROVIDER in .env: vectors made by one
model can't be searched with another (notebook 04, mistake 6).

Usage (from the project root):
    python -m scripts.create_embeddings
"""
from app.database.repositories import init_db
from app.services.ingestion_service import reindex_all


def main() -> None:
    init_db()
    result = reindex_all()
    print(f"Re-indexed {result['reindexed']} document(s).")
    for f in result["failed"]:
        print(f"FAILED {f['filename']}: {f['error']}")


if __name__ == "__main__":
    main()
