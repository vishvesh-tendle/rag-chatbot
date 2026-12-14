"""Database-level security that does not depend on the Python code: roles, grants, row
level security and the ingest job queue. Needs TEST_ADMIN_DATABASE_URL (see conftest)."""
import uuid

import pytest

pytest.importorskip("psycopg")
import psycopg  # noqa: E402


@pytest.fixture
def two_users(pg_server):
    ids = [str(uuid.uuid4()), str(uuid.uuid4())]
    with psycopg.connect(pg_server["admin"], autocommit=True) as conn:
        for uid in ids:
            conn.execute("insert into auth.users (id, email) values (%s, %s)", (uid, f"{uid}@example.test"))
            conn.execute("insert into public.documents (owner_id, filename, storage_path, file_type, embedding_model)"
                         " values (%s, 'a.txt', %s, 'txt', 'm')", (uid, f"{uid}/a.txt"))
    yield ids
    with psycopg.connect(pg_server["admin"], autocommit=True) as conn:
        for uid in ids:
            conn.execute("delete from auth.users where id = %s", (uid,))


def as_role(conn, role, user_id=None):
    conn.execute(f"set local role {role}")
    if user_id:
        conn.execute("select set_config('request.jwt.claim.sub', %s, true)", (user_id,))


def test_a_signed_in_browser_session_sees_only_its_own_documents_and_cannot_write(pg_server, two_users):
    mine, theirs = two_users
    with psycopg.connect(pg_server["admin"]) as conn:
        as_role(conn, "authenticated", mine)
        rows = conn.execute("select owner_id::text from public.documents").fetchall()
        assert rows == [(mine,)]
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("insert into public.documents (owner_id, filename, storage_path, file_type, embedding_model)"
                         " values (%s, 'x', 'x', 'txt', 'm')", (mine,))
        conn.rollback()
        as_role(conn, "authenticated", mine)
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("delete from public.documents")
        conn.rollback()
        as_role(conn, "authenticated", mine)
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("select count(*) from public.chunks")  # chunks are not exposed to browsers


def test_anonymous_visitors_get_nothing(pg_server, two_users):
    with psycopg.connect(pg_server["admin"]) as conn:
        as_role(conn, "anon")
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("select * from public.documents")


def test_the_retrieval_function_is_not_callable_from_the_browser(pg_server, two_users):
    vec = "[" + ",".join(["0.1"] * 1536) + "]"
    with psycopg.connect(pg_server["admin"]) as conn:
        as_role(conn, "authenticated", two_users[0])
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("select * from public.match_chunks(%s, %s::extensions.vector)", (two_users[0], vec))


def test_the_job_queue_leases_retries_and_gives_up(pg_server, two_users):
    doc = None
    with psycopg.connect(pg_server["admin"], autocommit=True) as admin:
        doc = admin.execute("select id from public.documents where owner_id = %s", (two_users[0],)).fetchone()[0]
        admin.execute("insert into public.ingest_jobs (document_id) values (%s)", (doc,))

        def claim():
            with psycopg.connect(pg_server["api"], autocommit=True) as api:
                return api.execute("select state, attempts from public.claim_ingest_job()").fetchall()

        assert claim() == [("running", 1)]
        assert claim() == []  # leased: a second worker gets nothing
        admin.execute("update public.ingest_jobs set locked_until = now() - interval '1 minute'")
        assert claim() == [("running", 2)]  # lease expired: the job is picked up again
        admin.execute("update public.ingest_jobs set locked_until = now() - interval '1 minute', attempts = 5")
        assert claim() == []  # five attempts used: left for a person to look at
        admin.execute("delete from public.documents where id = %s", (doc,))
        assert admin.execute("select count(*) from public.ingest_jobs where document_id = %s", (doc,)).fetchone()[0] == 0


def test_similarity_search_uses_the_hnsw_index_for_unfiltered_queries(pg_server, pg_user):
    with psycopg.connect(pg_server["admin"]) as conn:
        doc = conn.execute(
            "insert into public.documents (owner_id, filename, storage_path, file_type, embedding_model)"
            " values (%s, 'big.txt', %s, 'txt', 'm') returning id", (pg_user, f"{pg_user}/big.txt")).fetchone()[0]
        conn.execute(
            "insert into public.chunks (document_id, owner_id, chunk_index, content, embedding)"
            " select %s, %s, g, 'c' || g, (select array_agg(random() - 0.5) from generate_series(1, 1536))::extensions.vector"
            " from generate_series(1, 1500) g", (doc, pg_user))
        conn.execute("analyze public.chunks")
        conn.execute("set local enable_seqscan = off")
        conn.execute("set local search_path = public, extensions")
        plan = "\n".join(r[0] for r in conn.execute(
            "explain (costs off) select id from public.chunks"
            " order by embedding <=> (select embedding from public.chunks limit 1) limit 3"))
        assert "chunks_embedding_hnsw" in plan
        conn.rollback()
