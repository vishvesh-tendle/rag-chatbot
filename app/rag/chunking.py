"""Chunking (notebook 03): recursive splitting that keeps metadata and adds chunk ids."""
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.rag.chunk_config import ChunkConfig, default_config


def split_documents(docs: list[Document], config: ChunkConfig | None = None) -> list[Document]:
    cfg = config or default_config()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
        length_function=len,
    )
    chunks = splitter.split_documents(docs)  # metadata is copied onto every chunk

    # Stable ids help debugging, retrieval tracing and evaluation (notebook 03, section 25).
    for i, chunk in enumerate(chunks):
        stem = Path(str(chunk.metadata.get("source", "doc"))).stem
        chunk.metadata = {**chunk.metadata, "chunk_index": i, "chunk_id": f"{stem}_chunk_{i:03d}"}
    return chunks


def chunk_statistics(chunks: list[Document]) -> dict:
    lengths = [len(c.page_content) for c in chunks]
    return {
        "chunks": len(lengths),
        "minimum": min(lengths, default=0),
        "maximum": max(lengths, default=0),
        "average": round(sum(lengths) / len(lengths), 2) if lengths else 0,
    }
