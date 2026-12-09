"""Context injection (notebook 01, sections 15-16): retrieved chunks -> prompt."""
from app.llm.prompts import RAG_PROMPT
from app.models.chunk import RetrievedChunk


def format_context(chunks: list[RetrievedChunk]) -> str:
    parts = []
    for i, c in enumerate(chunks, start=1):
        src = c.metadata.get("source", "unknown")
        page = c.metadata.get("page")
        label = f"{src}, page {page}" if page else str(src)
        parts.append(f"[Source {i}: {label}]\n{c.content}")
    return "\n\n".join(parts)


def build_prompt(question: str, chunks: list[RetrievedChunk]):
    return RAG_PROMPT.invoke({"context": format_context(chunks), "question": question})
