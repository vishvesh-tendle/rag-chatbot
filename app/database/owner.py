"""Who the current request belongs to.

The Postgres backend scopes every query to one owner (row level security plus an explicit
owner filter). The owner is a user id taken from a verified token; the API sets it per
request (Phase 2). Until then tests and scripts set it with `as_owner(...)`.
It lives in a ContextVar, so concurrent requests never see each other's value.
"""
import uuid
from contextlib import contextmanager
from contextvars import ContextVar

from app.database.errors import OwnerRequired

_owner: ContextVar[str | None] = ContextVar("rag_owner", default=None)


def normalise(user_id: str | uuid.UUID) -> str:
    """Canonical lower-case UUID text. Raises ValueError for anything else."""
    return str(uuid.UUID(str(user_id)))


@contextmanager
def as_owner(user_id: str | uuid.UUID):
    token = _owner.set(normalise(user_id))
    try:
        yield
    finally:
        _owner.reset(token)


def current_owner() -> str:
    owner = _owner.get()
    if owner is None:
        raise OwnerRequired("No signed-in user: this storage backend needs one.")
    return owner


def bind_owner(user_id: str | uuid.UUID | None) -> None:
    """Set the owner for the rest of the current request (the sign-in check calls this).
    Each request runs in its own context, so no reset is needed."""
    _owner.set(None if user_id is None else normalise(user_id))
