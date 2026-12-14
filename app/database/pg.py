"""Pooled Postgres connections (psycopg 3) for the `postgres` storage backend.

Designed for serverless: a small pool per process, no prepared statements (Supabase's
transaction pooler on port 6543 cannot keep them), and every unit of work is one
transaction that first sets `app.user_id`, which the row level security policies read.
Connect as the least-privileged `rag_api` role, never as `postgres`.
"""
import logging
import threading
from contextlib import contextmanager

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool, PoolTimeout

from app.config import get_settings
from app.database.errors import BackendNotAvailable
from app.database.owner import current_owner

log = logging.getLogger(__name__)

_lock = threading.Lock()
_pools: dict[tuple[str, int], ConnectionPool] = {}


def get_pool() -> ConnectionPool:
    s = get_settings()
    if not s.database_url:
        raise BackendNotAvailable(
            "STORAGE_BACKEND=postgres needs DATABASE_URL (the connection string of the "
            "`rag_api` role). See README, section 'Postgres backend'."
        )
    key = (s.database_url, s.db_pool_max)
    with _lock:
        pool = _pools.get(key)
        if pool is None:
            pool = ConnectionPool(
                s.database_url,
                min_size=1,
                max_size=s.db_pool_max,
                timeout=s.db_connect_timeout,
                max_idle=60,
                max_lifetime=15 * 60,
                kwargs={"row_factory": dict_row, "prepare_threshold": None,
                        "connect_timeout": s.db_connect_timeout},
                check=ConnectionPool.check_connection,
                open=False,
            )
            pool.open(wait=False)
            _pools[key] = pool
        return pool


def close_pools() -> None:
    with _lock:
        pools = list(_pools.values())
        _pools.clear()
    for pool in pools:
        pool.close()


@contextmanager
def owner_cursor():
    """One transaction as the current owner. Commits on success, rolls back on error."""
    owner = current_owner()
    try:
        with get_pool().connection() as conn, conn.cursor() as cur:
            cur.execute("select set_config('app.user_id', %s, true)", (owner,))
            yield cur
    except (psycopg.OperationalError, PoolTimeout) as exc:
        # The message can name the host and user, so keep it out of API responses.
        log.warning("database connection failed: %s", exc)
        raise BackendNotAvailable(
            "The database could not be reached. Check DATABASE_URL, that the database is "
            "running, and that you are using the pooled connection string."
        ) from exc


def ping() -> None:
    """Prove the database answers and the schema is there. Needs no user."""
    try:
        with get_pool().connection() as conn:
            row = conn.execute("select to_regclass('public.chunks') as t").fetchone()
        if row["t"] is None:
            raise BackendNotAvailable("The database has no schema. Run the migrations.")
    except (psycopg.OperationalError, PoolTimeout) as exc:
        log.warning("database ping failed: %s", exc)
        raise BackendNotAvailable("The database could not be reached.") from exc
