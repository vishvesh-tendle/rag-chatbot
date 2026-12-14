from fastapi import APIRouter, Depends

from app.api.auth import limit_read
from app.api.dependencies import settings_dep
from app.config import Settings
from app.database import repositories, vector_store
from app.llm.client import llm_configured

router = APIRouter(tags=["health"])


@router.get("/health", dependencies=[Depends(limit_read)])
def health(s: Settings = Depends(settings_dep)):
    try:
        documents = len(repositories.list_documents())
        chunks = vector_store.count()
        storage = "ok"
    except Exception as exc:
        documents, chunks, storage = 0, 0, f"error: {exc}"

    return {
        "status": "ok",
        "storage": storage,
        "documents": documents,
        "chunks": chunks,
        "llm_configured": llm_configured(),
        "chat_model": s.chat_model,
        "embedding_model": f"{s.embedding_provider}:{s.embedding_model}",
        # Defaults the UI starts its RAG settings from.
        "defaults": {
            "top_k": s.top_k,
            "threshold": s.similarity_threshold,
            "chunk_size": s.chunk_size,
            "chunk_overlap": s.chunk_overlap,
        },
    }
