from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from openai import APIConnectionError, APIStatusError

from app.api.routes import chat, documents, health
from app.database.repositories import init_db
from app.database.errors import BackendNotAvailable, EmbeddingModelMismatch, InvalidFilter, OwnerRequired
from app.llm.client import EmbeddingModelUnavailable, LLMNotConfigured


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()  # creates data/uploads and the SQLite table on first run
    yield


app = FastAPI(title="RAG Chatbot API", version="1.0", lifespan=lifespan)

# Local use only. Restrict origins if you ever expose this beyond your machine.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"],
    allow_methods=["*"],
    allow_headers=["*"],
)



# Setup problems the user can fix get a readable message instead of "Internal Server Error".
@app.exception_handler(LLMNotConfigured)
@app.exception_handler(EmbeddingModelUnavailable)
@app.exception_handler(BackendNotAvailable)
async def _service_unavailable(_: Request, exc: Exception):
    return JSONResponse({"detail": str(exc)}, status_code=503)


@app.exception_handler(OwnerRequired)
async def _sign_in_required(_: Request, exc: Exception):
    return JSONResponse({"detail": "Sign in required."}, status_code=401)


@app.exception_handler(InvalidFilter)
async def _bad_filter(_: Request, exc: Exception):
    return JSONResponse({"detail": str(exc)}, status_code=422)


@app.exception_handler(EmbeddingModelMismatch)
async def _index_conflict(_: Request, exc: Exception):
    return JSONResponse({"detail": str(exc)}, status_code=409)


# The LLM provider rejected or couldn't answer the request (bad key, no credit, model name
# wrong, Ollama not running). Tell the user what happened instead of "Internal Server Error".
@app.exception_handler(APIStatusError)
@app.exception_handler(APIConnectionError)
async def _llm_provider_error(_: Request, exc: Exception):
    if isinstance(exc, APIConnectionError):
        msg = (
            "Could not reach the LLM server. If you use Ollama, make sure it is running and "
            "LLM_BASE_URL is correct; otherwise check your internet connection."
        )
    else:
        status = getattr(exc, "status_code", "?")
        hints = {
            401: "The API key was rejected. Check OPENAI_API_KEY in .env, then restart.",
            404: "The model was not found or has been retired. Set CHAT_MODEL in .env to a current model (see platform.openai.com/docs/models), then restart.",
            429: "Rate limit or no credit left on the API account.",
        }
        msg = f"The LLM provider returned an error ({status}). " + hints.get(status, str(exc))
    return JSONResponse({"detail": msg}, status_code=502)


app.include_router(health.router)
app.include_router(documents.router)
app.include_router(chat.router)
