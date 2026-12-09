from fastapi import APIRouter

from app.models.chat import ChatRequest, ChatResponse
from app.services.chat_service import chat

router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
def chat_endpoint(req: ChatRequest):
    # Configuration problems (no LLM, embedding model unavailable or changed) are turned
    # into clear 503/409 responses by the exception handlers in app/api/main.py.
    return chat(req)
