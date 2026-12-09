import pytest
from langchain_core.documents import Document

from app.rag.chunk_config import ChunkConfig
from app.rag.chunking import chunk_statistics, split_documents

TEXT = (
    "ANNUAL LEAVE POLICY\n\nEmployees receive 24 days of paid annual leave.\n\n"
    "REMOTE WORK POLICY\n\nEmployees may work remotely up to three days per week.\n\n"
) * 6


def _doc():
    return [Document(page_content=TEXT, metadata={"source": "handbook.txt", "year": 2026})]


def test_metadata_is_preserved_and_chunk_ids_added():
    chunks = split_documents(_doc(), ChunkConfig(200, 20))
    assert len(chunks) > 1
    assert all(c.metadata["source"] == "handbook.txt" and c.metadata["year"] == 2026 for c in chunks)
    assert chunks[0].metadata["chunk_id"] == "handbook_chunk_000"
    assert chunks[1].metadata["chunk_index"] == 1


def test_smaller_chunks_make_more_chunks():
    small = split_documents(_doc(), ChunkConfig(150, 0))
    large = split_documents(_doc(), ChunkConfig(600, 60))
    assert len(small) > len(large)


def test_no_chunk_exceeds_chunk_size():
    chunks = split_documents(_doc(), ChunkConfig(200, 20))
    assert max(len(c.page_content) for c in chunks) <= 200


def test_statistics():
    stats = chunk_statistics(split_documents(_doc(), ChunkConfig(200, 20)))
    assert stats["chunks"] > 1 and stats["minimum"] <= stats["average"] <= stats["maximum"]


@pytest.mark.parametrize("size,overlap", [(100, 100), (100, 150), (0, 0), (100, -1)])
def test_invalid_config_rejected(size, overlap):
    with pytest.raises(ValueError):
        ChunkConfig(size, overlap)
