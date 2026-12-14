"""One place that turns exceptions into HTTP answers.

In development the answer says how to fix the problem. Everywhere else it says only that
something failed, plus the request id; the detail goes to the log, where the id finds it.
"""
import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from openai import APIConnectionError, APIStatusError
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.config import get_settings
from app.database.errors import BackendNotAvailable, EmbeddingModelMismatch, InvalidFilter, OwnerRequired
from app.llm.client import EmbeddingModelUnavailable, LLMNotConfigured
from app.observability import request_id_var
from app.security.jwt_auth import AuthUnavailable
from app.security.rate_limit import RateLimited

log = logging.getLogger("rag.errors")


def reply(status: int, detail, headers: dict | None = None) -> JSONResponse:
    return JSONResponse({"detail": detail, "request_id": request_id_var.get()}, status_code=status, headers=headers)


def _hint(developer_text: str, generic_text: str) -> str:
    return developer_text if get_settings().expose_error_details else generic_text


def _unavailable(_: Request, exc: Exception):
    log.warning("service unavailable: %s", exc, exc_info=exc)
    return reply(503, _hint(str(exc), "The service is temporarily unavailable. Please try again shortly."))


def _llm_provider_error(_: Request, exc: Exception):
    log.warning("language model provider error: %s", exc, exc_info=exc)
    if not get_settings().expose_error_details:
        return reply(502, "The language model could not answer right now. Please try again.")
    if isinstance(exc, APIConnectionError):
        msg = ("Could not reach the LLM server. If you use Ollama, make sure it is running and "
               "LLM_BASE_URL is correct; otherwise check your internet connection.")
    else:
        status = getattr(exc, "status_code", "?")
        hints = {
            401: "The API key was rejected. Check OPENAI_API_KEY in .env, then restart.",
            404: "The model was not found or has been retired. Set CHAT_MODEL in .env to a current model (see platform.openai.com/docs/models), then restart.",
            429: "Rate limit or no credit left on the API account.",
        }
        msg = f"The LLM provider returned an error ({status}). " + hints.get(status, str(exc))
    return reply(502, msg)


def install(app: FastAPI) -> None:
    for exc_type in (LLMNotConfigured, EmbeddingModelUnavailable, BackendNotAvailable, AuthUnavailable):
        app.add_exception_handler(exc_type, _unavailable)
    for exc_type in (APIStatusError, APIConnectionError):
        app.add_exception_handler(exc_type, _llm_provider_error)

    @app.exception_handler(EmbeddingModelMismatch)
    async def _index_conflict(_: Request, exc: Exception):
        log.warning("embedding model mismatch: %s", exc)
        return reply(409, _hint(str(exc), "The search index needs to be rebuilt. Please contact the administrator."))

    @app.exception_handler(OwnerRequired)
    async def _sign_in_required(_: Request, exc: Exception):
        return reply(401, "Sign in required.", {"WWW-Authenticate": "Bearer"})

    @app.exception_handler(InvalidFilter)
    async def _bad_filter(_: Request, exc: Exception):
        return reply(422, str(exc))  # about the caller's own input, so safe to show

    @app.exception_handler(RateLimited)
    async def _too_many(_: Request, exc: RateLimited):
        return reply(429, f"Too many requests. Try again in {exc.retry_after} seconds.",
                     {"Retry-After": str(exc.retry_after)})

    @app.exception_handler(PermissionError)
    async def _not_yours(_: Request, exc: Exception):
        return reply(404, "Not found.")

    @app.exception_handler(RequestValidationError)
    async def _invalid(_: Request, exc: RequestValidationError):
        # Say which fields are wrong, but never echo what was sent (it may be a secret or large).
        problems = [{"loc": list(e.get("loc", ())), "msg": e.get("msg", "invalid")} for e in exc.errors()]
        return reply(422, problems)

    @app.exception_handler(StarletteHTTPException)
    async def _http(_: Request, exc: StarletteHTTPException):
        return reply(exc.status_code, exc.detail, dict(exc.headers or {}))
