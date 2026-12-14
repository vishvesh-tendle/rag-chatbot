"""Liveness and readiness probes. Public, and they reveal nothing about the data."""
import logging

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app.config import get_settings

router = APIRouter(prefix="/health", tags=["probes"])
log = logging.getLogger(__name__)


@router.get("/live")
def live():
    """The process is up. No dependencies are touched."""
    return {"status": "ok"}


@router.get("/ready")
def ready():
    """The process can serve requests: its storage answers."""
    try:
        if get_settings().storage_backend == "postgres":
            from app.database import pg

            pg.ping()
        else:
            from app.database import backends

            backends.documents().init_db()
            backends.vectors().count()
        return {"status": "ready"}
    except Exception as exc:
        log.warning("not ready: %s", exc)
        return JSONResponse({"status": "not_ready"}, status_code=503)
