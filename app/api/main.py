import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import errors
from app.api.auth import require_user
from app.api.routes import chat, documents, health, probes
from app.config import get_settings
from app.database.repositories import init_db
from app.observability import RequestContextMiddleware, configure_logging
from app.security import startup

log = logging.getLogger("rag.app")


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    configure_logging(s.json_logs, s.log_level)
    startup.check(s)  # production refuses to start with unsafe settings
    init_db()  # local backend: creates data/uploads and the SQLite table on first run
    log.info("started", extra={"fields": {"env": s.app_env, "backend": s.storage_backend,
                                          "auth": s.auth_enabled, "rate_limits": s.rate_limits_enabled}})
    yield


def create_app() -> FastAPI:
    s = get_settings()
    production = s.app_env == "production"
    app = FastAPI(
        title="RAG Chatbot API", version="1.0", lifespan=lifespan,
        # Interactive docs list every route; keep them off where the public can reach them.
        docs_url=None if production else "/docs",
        redoc_url=None, openapi_url=None if production else "/openapi.json",
    )
    # Added first so it is innermost: CORS answers preflight requests before anything else.
    app.add_middleware(RequestContextMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=s.cors_origin_list,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
        expose_headers=["X-Request-ID", "Retry-After"],
        allow_credentials=False,  # tokens travel in the Authorization header, never in cookies
    )
    errors.install(app)

    app.include_router(probes.router)  # public: liveness and readiness only
    protected = [Depends(require_user)]
    app.include_router(health.router, dependencies=protected)
    app.include_router(documents.router, dependencies=protected)
    app.include_router(chat.router, dependencies=protected)
    return app


app = create_app()
