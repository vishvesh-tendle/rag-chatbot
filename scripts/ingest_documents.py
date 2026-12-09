"""Bulk-index a folder without the UI (the offline ingestion pipeline, notebook 05, section 26).

Usage (from the project root):
    python -m scripts.ingest_documents            # indexes data/sample
    python -m scripts.ingest_documents path/to/folder
"""
import sys
from pathlib import Path

from app.database.repositories import init_db, list_documents
from app.rag.document_loader import SUPPORTED
from app.services.ingestion_service import ingest_file


def main() -> None:
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "data/sample")
    if not folder.is_dir():
        sys.exit(f"Folder not found: {folder}")

    init_db()
    already = {d["filename"] for d in list_documents()}
    files = [p for p in sorted(folder.rglob("*")) if p.suffix.lower() in SUPPORTED]
    if not files:
        sys.exit(f"No supported files ({', '.join(sorted(SUPPORTED))}) in {folder}")

    for path in files:
        if path.name in already:
            print(f"skip   {path.name} (already indexed)")
            continue
        try:
            res = ingest_file(path.read_bytes(), path.name)
            print(f"ok     {path.name}: {res.chunks_created} chunks")
        except Exception as exc:
            print(f"FAILED {path.name}: {exc}")


if __name__ == "__main__":
    main()
