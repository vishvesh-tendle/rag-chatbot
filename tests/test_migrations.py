"""The migration runner and the schema it builds. Needs TEST_ADMIN_DATABASE_URL (see conftest)."""
import shutil

import pytest

pytest.importorskip("psycopg")
import psycopg  # noqa: E402

from scripts import db_migrate  # noqa: E402


def run(url, **kw):
    lines = []
    done = db_migrate.run(url, out=lines.append, **kw)
    return done, lines


def test_migrations_apply_to_an_empty_database_and_reapply_cleanly(make_database):
    url = make_database()
    done, _ = run(url, local_stubs=True)
    assert len(done) == len(db_migrate.migration_files()) >= 2

    again, lines = run(url, local_stubs=True)  # second run: nothing new, nothing breaks
    assert again == [] and lines == ["nothing to apply"]

    with psycopg.connect(url) as conn:
        tables = {r[0] for r in conn.execute(
            "select table_name from information_schema.tables where table_schema = 'public'")}
        assert {"profiles", "documents", "chunks", "ingest_jobs", "schema_migrations"} <= tables
        assert conn.execute("select count(*) from public.schema_migrations").fetchone()[0] == len(done)


def test_dry_run_changes_nothing(make_database):
    url = make_database()
    _, lines = run(url, dry_run=True, local_stubs=True)
    assert all(line.startswith("would apply") for line in lines) and lines
    with psycopg.connect(url) as conn:
        assert conn.execute("select to_regclass('public.documents')").fetchone()[0] is None


def test_a_migration_edited_after_it_was_applied_is_refused(make_database, tmp_path, monkeypatch):
    url = make_database()
    copy = tmp_path / "migrations"
    shutil.copytree(db_migrate.MIGRATIONS, copy)
    monkeypatch.setattr(db_migrate, "MIGRATIONS", copy)
    run(url, local_stubs=True)
    first = sorted(copy.glob("*.sql"))[0]
    first.write_text(first.read_text() + "\n-- sneaky edit\n")
    with pytest.raises(SystemExit, match="changed after it was applied"):
        run(url)


def test_line_endings_do_not_change_the_checksum(tmp_path):
    text = "create table x (id int);\nselect 1;\n"
    assert db_migrate.checksum(text) == db_migrate.checksum(text.replace("\n", "\r\n"))


def test_a_database_that_is_not_local_is_refused_without_connecting():
    with pytest.raises(SystemExit, match="not a local database"):
        db_migrate.run("postgresql://admin:pw@db.abcdefgh.supabase.co:5432/postgres")


def test_the_pooled_remote_host_is_refused_too():
    with pytest.raises(SystemExit, match="not a local database"):
        db_migrate.run("postgresql://postgres.abc:pw@aws-0-us-east-1.pooler.supabase.com:6543/postgres")


def test_schema_constraints_hold(pg_server, pg_user):
    with psycopg.connect(pg_server["admin"]) as conn:
        # unsupported file type, overlap >= size, negative counts
        for sql in (
            "insert into public.documents (owner_id, filename, storage_path, file_type, embedding_model)"
            " values (%s, 'a', 'p1', 'exe', 'm')",
            "insert into public.documents (owner_id, filename, storage_path, file_type, embedding_model, chunk_size, chunk_overlap)"
            " values (%s, 'a', 'p2', 'txt', 'm', 100, 100)",
            "insert into public.documents (owner_id, filename, storage_path, file_type, embedding_model, chunk_count)"
            " values (%s, 'a', 'p3', 'txt', 'm', -1)",
        ):
            with pytest.raises(psycopg.errors.CheckViolation):
                conn.execute(sql, (pg_user,))
            conn.rollback()


def test_deleting_a_user_removes_all_their_data(pg_server):
    import uuid

    uid = str(uuid.uuid4())
    with psycopg.connect(pg_server["admin"], autocommit=True) as conn:
        conn.execute("insert into auth.users (id, email) values (%s, 'x@example.test')", (uid,))
        doc = conn.execute(
            "insert into public.documents (owner_id, filename, storage_path, file_type, embedding_model)"
            " values (%s, 'a', %s, 'txt', 'm') returning id", (uid, f"{uid}/a")).fetchone()[0]
        vec = "[" + ",".join(["0.1"] * 1536) + "]"
        conn.execute("insert into public.chunks (document_id, owner_id, chunk_index, content, embedding)"
                     " values (%s, %s, 0, 'c', %s::extensions.vector)", (doc, uid, vec))
        conn.execute("delete from auth.users where id = %s", (uid,))
        assert conn.execute("select count(*) from public.documents where owner_id = %s", (uid,)).fetchone()[0] == 0
        assert conn.execute("select count(*) from public.chunks where owner_id = %s", (uid,)).fetchone()[0] == 0
