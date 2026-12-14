"""Orchestrates the two flows from notebook 01, section 4.

A. Indexing:           Load -> Chunk -> Embed -> Store      (index_documents)
B. Question answering: Retrieve -> Inject context -> LLM    (answer)
"""
from langchain_core.documents import Document

from app.llm import client
from app.llm.prompts import NO_ANSWER, sanitise_answer
from app.models.chat import ChatResponse
from app.rag.chunk_config import ChunkConfig
from app.rag.chunking import split_documents
from app.rag.context_injection import build_prompt
from app.rag.similarity_search import retrieve
from app.rag.vector_search import index_chunks


def index_documents(document_id: str, docs: list[Document], config: ChunkConfig | None = None) -> int:
    chunks = split_documents(docs, config)
    return index_chunks(document_id, chunks)


def answer(question: str, k: int | None = None, threshold: float | None = None,
           filter: dict | None = None) -> ChatResponse:
    chunks = retrieve(question, k=k, threshold=threshold, filter=filter)

    # Nothing relevant retrieved: skip the LLM call and answer deterministically.
    if not chunks:
        return ChatResponse(question=question, answer=NO_ANSWER, sources=[])

    response = client.get_chat_model().invoke(build_prompt(question, chunks))
    return ChatResponse(question=question, answer=sanitise_answer(str(response.content)), sources=chunks)
