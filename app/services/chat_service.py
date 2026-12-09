from app.models.chat import ChatRequest, ChatResponse
from app.rag.rag_pipeline import answer


def chat(req: ChatRequest) -> ChatResponse:
    # Thin on purpose: chat history, logging or per-user filters would be added here.
    return answer(req.question, k=req.top_k, threshold=req.threshold, filter=req.filter)
