"""FastAPI dependencies: who is calling, and are they within their limits."""
import logging

from fastapi import Depends, HTTPException, Request
from fastapi.concurrency import run_in_threadpool

from app.config import get_settings
from app.database.owner import bind_owner
from app.observability import request_state_var
from app.security import rate_limit
from app.security.jwt_auth import AuthError, Identity, verify_token

log = logging.getLogger(__name__)


def _unauthorised() -> HTTPException:
    # One answer for every failure, so a caller learns nothing about why a token was refused.
    return HTTPException(401, "Sign in required.", headers={"WWW-Authenticate": "Bearer"})


async def require_user(request: Request) -> Identity | None:
    """Check the bearer token and make its user the owner of this request's data.

    With sign-in off (the local backend) this does nothing. Unlike the owner a test sets by
    hand, a request never inherits an owner it did not prove.
    """
    if not get_settings().auth_enabled:
        return None
    bind_owner(None)
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise _unauthorised()
    try:
        identity = await run_in_threadpool(verify_token, token.strip())  # may fetch keys: blocking
    except AuthError as exc:
        log.info("sign-in refused: %s", exc)
        raise _unauthorised() from exc
    bind_owner(identity.user_id)
    state = request_state_var.get()
    if state is not None:
        state["user_id"] = identity.user_id
    return identity


def _limit(kind: str):
    def dependency(identity: Identity | None = Depends(require_user)) -> None:
        if get_settings().rate_limits_enabled:
            rate_limit.enforce(kind, identity.user_id if identity else "local")
    dependency.__name__ = f"limit_{kind}"
    return dependency


limit_chat = _limit("chat")
limit_upload = _limit("upload")
limit_read = _limit("read")
