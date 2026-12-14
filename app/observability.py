"""Structured logs with request ids, and redaction of secrets.

Every line is one JSON object (text in development). A request id is attached to every line
logged while handling a request, and returned to the caller in `X-Request-ID`, so a user's
error report can be matched to the server log. Anything that looks like a token, key, password
or connection string is replaced before the line is written.
"""
import json
import logging
import re
import sys
import time
import uuid
from contextvars import ContextVar
from datetime import datetime, timezone

from starlette.datastructures import MutableHeaders
from starlette.responses import JSONResponse

request_id_var: ContextVar[str] = ContextVar("request_id", default="-")
# Mutable per-request record. The sign-in check fills in `user_id` so the access line can show it.
request_state_var: ContextVar[dict | None] = ContextVar("request_state", default=None)

_REDACTIONS = [
    (re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]+"), "Bearer [redacted]"),
    (re.compile(r"\beyJ[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]*"), "[redacted-jwt]"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{12,}"), "[redacted-key]"),
    (re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://[^\s:/@]+):[^\s@/]+@"), r"\1:[redacted]@"),
    (re.compile(r"(?i)\b(password|passwd|secret|token|api[_-]?key|apikey|authorization)(\"?\s*[=:]\s*\"?)(?!\[redacted)[^\s,;&\"']+"),
     r"\1\2[redacted]"),
]
_SAFE_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{8,64}$")


def redact(text: str) -> str:
    for pattern, replacement in _REDACTIONS:
        text = pattern.sub(replacement, text)
    return text


class RedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = redact(record.getMessage())
        record.args = None
        if record.exc_info and not record.exc_text:
            record.exc_text = logging.Formatter().formatException(record.exc_info)
        if record.exc_text:
            record.exc_text = redact(record.exc_text)
        return True


def _context() -> dict:
    state = request_state_var.get() or {}
    out = {"request_id": request_id_var.get()}
    if state.get("user_id"):
        out["user_id"] = state["user_id"]
    return out


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "ts": datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            **_context(),
            **getattr(record, "fields", {}),
        }
        if record.exc_info or record.exc_text:
            entry["exception"] = record.exc_text or self.formatException(record.exc_info)
        return redact(json.dumps(entry, default=str))


class TextFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        ctx = _context()
        base = f"{self.formatTime(record, '%H:%M:%S')} {record.levelname:<7} [{ctx['request_id']}] {record.name}: {record.getMessage()}"
        fields = getattr(record, "fields", None)
        if fields:
            base += " " + " ".join(f"{k}={v}" for k, v in fields.items())
        if record.exc_info or record.exc_text:
            base += "\n" + (record.exc_text or self.formatException(record.exc_info))
        return redact(base)


class _StdoutHandler(logging.StreamHandler):
    """Writes to whatever `sys.stdout` is at the moment of each line, so captured or
    redirected output (tests, reloads) is honoured."""

    def __init__(self):
        super().__init__(sys.stdout)

    @property
    def stream(self):
        return sys.stdout

    @stream.setter
    def stream(self, _):
        pass


def configure_logging(json_logs: bool, level: str = "INFO") -> None:
    """Idempotent: safe to call on every start."""
    root = logging.getLogger()
    root.setLevel(level.upper() if level.upper() in logging.getLevelNamesMapping() else "INFO")
    for h in list(root.handlers):
        if getattr(h, "_rag_handler", False):
            root.removeHandler(h)
    handler = _StdoutHandler()
    handler._rag_handler = True  # type: ignore[attr-defined]
    handler.setFormatter(JsonFormatter() if json_logs else TextFormatter())
    handler.addFilter(RedactingFilter())
    root.addHandler(handler)
    # We log each request ourselves, with the request id and user.
    logging.getLogger("uvicorn.access").disabled = True
    for noisy in ("httpx", "httpcore", "openai", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


log = logging.getLogger("rag.request")


class RequestContextMiddleware:
    """Request id, access log, security headers, and a safe 500 for anything unexpected."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        incoming = dict(scope["headers"]).get(b"x-request-id", b"").decode("latin-1")
        request_id = incoming if _SAFE_REQUEST_ID.match(incoming) else uuid.uuid4().hex
        state = {"user_id": None}
        t_id, t_state = request_id_var.set(request_id), request_state_var.set(state)
        started = time.perf_counter()
        status = {"code": 500, "started": False}

        async def send_wrapper(message):
            if message["type"] == "http.response.start":
                status["code"], status["started"] = message["status"], True
                headers = MutableHeaders(scope=message)
                headers["X-Request-ID"] = request_id
                headers["X-Content-Type-Options"] = "nosniff"
                headers["Cache-Control"] = "no-store"
                headers["Content-Security-Policy"] = "default-src 'none'; frame-ancestors 'none'"
                headers["Referrer-Policy"] = "no-referrer"
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        except Exception:
            log.exception("unhandled error")
            if not status["started"]:
                body = {"detail": "Something went wrong on our side.", "request_id": request_id}
                await JSONResponse(body, status_code=500)(scope, receive, send_wrapper)
        finally:
            log.info("request", extra={"fields": {
                "method": scope["method"], "path": scope["path"], "status": status["code"],
                "duration_ms": round((time.perf_counter() - started) * 1000, 1),
            }})
            request_id_var.reset(t_id)
            request_state_var.reset(t_state)
