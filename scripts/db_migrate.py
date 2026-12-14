"""Apply the SQL files in supabase/migrations to a Postgres database.

    python -m scripts.db_migrate --url postgresql://postgres:...@localhost:5432/rag --local-stubs
    python -m scripts.db_migrate --url ... --dry-run

Each file runs in its own transaction and is recorded in public.schema_migrations with a
checksum. Re-running applies nothing new; a file edited after it was applied is refused.
The connection must be an admin one (the migrations create roles and extensions); the app
itself connects later as the limited `rag_api` role.

Safety: a database that is not on this machine is refused unless you pass --allow-remote.
Do that only once you have approved the target (see the deployment checklist).
"""
import argparse
import hashlib
import os
import sys
from pathlib import Path

import psycopg
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict

ROOT = Path(__file__).resolve().parents[1]
MIGRATIONS = ROOT / "supabase" / "migrations"
LOCAL_STUBS = ROOT / "supabase" / "local" / "00_local_stubs.sql"
LOCAL_HOSTS = {"", "localhost", "127.0.0.1", "::1", "postgres", "db"}
LOCK_KEY = 7_262_014  # arbitrary; stops two runners migrating at once

TRACKING = """
create table if not exists public.schema_migrations (
    version    text primary key,
    checksum   text not null,
    applied_at timestamptz not null default now()
)
"""


def checksum(text: str) -> str:
    # Line endings must not matter: Windows checkouts may convert LF to CRLF.
    return hashlib.sha256(text.replace("\r\n", "\n").encode()).hexdigest()


def migration_files() -> list[Path]:
    return sorted(MIGRATIONS.glob("*.sql"))


def host_of(url: str) -> str:
    return conninfo_to_dict(url).get("host", "") or ""


def pending(applied: dict[str, str]) -> list[Path]:
    """Files not yet applied. Raises if an applied file was changed afterwards."""
    todo = []
    for path in migration_files():
        version = path.stem
        digest = checksum(path.read_text(encoding="utf-8"))
        if version in applied:
            if applied[version] != digest:
                raise SystemExit(f"{path.name} was changed after it was applied. "
                                 "Add a new migration instead of editing an applied one.")
        else:
            todo.append(path)
    return todo


def run(url: str, local_stubs: bool = False, dry_run: bool = False,
        allow_remote: bool = False, api_password_env: str | None = None, out=print) -> list[str]:
    host = host_of(url)
    if host not in LOCAL_HOSTS and not allow_remote:
        raise SystemExit(f"Refusing to migrate '{host}': it is not a local database. "
                         "Pass --allow-remote once you have approved this target.")
    done: list[str] = []
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute("select pg_advisory_lock(%s)", (LOCK_KEY,))
        try:
            if local_stubs and not dry_run:
                conn.execute(LOCAL_STUBS.read_text(encoding="utf-8"))
            conn.execute(TRACKING)
            applied = dict(conn.execute("select version, checksum from public.schema_migrations").fetchall())
            todo = pending(applied)
            for path in todo:
                if dry_run:
                    out(f"would apply {path.name}")
                    continue
                text = path.read_text(encoding="utf-8")
                with conn.transaction():
                    conn.execute(text)
                    conn.execute("insert into public.schema_migrations (version, checksum) values (%s, %s)",
                                 (path.stem, checksum(text)))
                out(f"applied {path.name}")
                done.append(path.name)
            if not todo:
                out("nothing to apply")
            if api_password_env and not dry_run:
                password = os.environ.get(api_password_env)
                if not password:
                    raise SystemExit(f"Environment variable {api_password_env} is empty.")
                conn.execute(sql.SQL("alter role rag_api with login password {}").format(sql.Literal(password)))
                out("set the rag_api password")
        finally:
            conn.execute("select pg_advisory_unlock(%s)", (LOCK_KEY,))
    return done


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=os.environ.get("MIGRATION_DATABASE_URL"),
                    help="admin connection string (or set MIGRATION_DATABASE_URL)")
    ap.add_argument("--local-stubs", action="store_true",
                    help="first create the stand-ins for Supabase's auth schema; plain Postgres only")
    ap.add_argument("--dry-run", action="store_true", help="list what would be applied")
    ap.add_argument("--allow-remote", action="store_true", help="allow a database that is not on this machine")
    ap.add_argument("--api-password-env", metavar="VAR",
                    help="name of an environment variable holding the password to give the rag_api role")
    a = ap.parse_args(argv)
    if not a.url:
        ap.error("--url or MIGRATION_DATABASE_URL is required")
    run(a.url, a.local_stubs, a.dry_run, a.allow_remote, a.api_password_env)


if __name__ == "__main__":
    main()
