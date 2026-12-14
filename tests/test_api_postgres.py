"""The HTTP API on Postgres with real tokens: every route as anonymous, user A, user B and an
admin. Needs TEST_ADMIN_DATABASE_URL (see conftest) and PyJWT."""
import uuid

import pytest
from fastapi.testclient import TestClient

pytest.importorskip("jwt")
psycopg = pytest.importorskip("psycopg")

from app.config import get_settings  # noqa: E402
from tests.conftest import HashEmbeddings, PaddedEmbeddings  # noqa: E402

LEAVE = ("leave.txt", b"Employees receive 24 days of paid annual leave each year.", "text/plain")
SECRET = ("salary.txt", b"The confidential executive salary budget is 900000 euros for the year.", "text/plain")


@pytest.fixture
def app_env(pg_server, signer, monkeypatch):
    from app.llm import client as llm

    monkeypatch.setenv("STORAGE_BACKEND", "postgres")
    monkeypatch.setenv("DATABASE_URL", pg_server["api"])
    monkeypatch.setenv("APP_ENV", "preview")
    monkeypatch.setenv("RATE_LIMIT_MODE", "off")  # the limits are tested elsewhere
    monkeypatch.setattr(llm, "get_embedding_model", lambda: PaddedEmbeddings(HashEmbeddings()))
    get_settings.cache_clear()


@pytest.fixture
def api(app_env):
    from app.api.main import create_app

    with TestClient(create_app()) as c:
        yield c


class Users:
    def __init__(self, admin_url, signer):
        self.admin_url, self.signer, self.ids = admin_url, signer, []

    def new(self, admin=False):
        uid = str(uuid.uuid4())
        with psycopg.connect(self.admin_url, autocommit=True) as conn:
            conn.execute("insert into auth.users (id, email) values (%s, %s)", (uid, f"{uid}@example.test"))
            if admin:
                conn.execute("update public.profiles set role = 'admin' where id = %s", (uid,))
        self.ids.append(uid)
        return uid, self.signer.header(uid)

    def remove(self, uid):
        with psycopg.connect(self.admin_url, autocommit=True) as conn:
            conn.execute("delete from auth.users where id = %s", (uid,))


@pytest.fixture
def users(pg_server, signer):
    u = Users(pg_server["admin"], signer)
    yield u
    for uid in u.ids:
        u.remove(uid)


def upload(api, headers, file=LEAVE):
    r = api.post("/documents/upload", files={"file": file}, headers=headers)
    assert r.status_code == 200, r.text
    return r.json()["document_id"]


def ask(api, headers, question, **extra):
    return api.post("/chat", json={"question": question, "threshold": 0.05, **extra}, headers=headers)


def test_the_whole_flow_works_for_a_signed_in_user(api, users):
    _, a = users.new()
    doc = upload(api, a)
    assert [d["filename"] for d in api.get("/documents", headers=a).json()] == ["leave.txt"]
    chat = ask(api, a, "How many days of paid annual leave?")
    assert chat.status_code == 200 and "24 days" in chat.json()["answer"]
    assert chat.json()["sources"][0]["document_id"] == doc
    health = api.get("/health", headers=a).json()
    assert health["documents"] == 1 and health["chunks"] >= 1
    assert api.delete(f"/documents/{doc}", headers=a).status_code == 200
    assert api.get("/documents", headers=a).json() == []


def test_user_b_cannot_see_ask_about_or_delete_user_a_s_documents(api, users):
    _, a = users.new()
    _, b = users.new()
    doc_a = upload(api, a, SECRET)

    assert api.get("/documents", headers=b).json() == []
    assert api.delete(f"/documents/{doc_a}", headers=b).status_code == 404
    health_b = api.get("/health", headers=b).json()
    assert health_b["documents"] == 0 and health_b["chunks"] == 0

    for extra in ({}, {"filter": {"document_id": doc_a}}, {"filter": {"source": "salary.txt"}}):
        r = ask(api, b, "What is the confidential executive salary budget?", **extra)
        assert r.status_code == 200
        assert r.json()["sources"] == [] and "900000" not in r.text

    assert [d["id"] for d in api.get("/documents", headers=a).json()] == [doc_a]  # untouched
    assert "900000" in ask(api, a, "What is the confidential executive salary budget?").text


def test_an_admin_sees_only_their_own_data_through_the_api(api, users):
    _, a = users.new()
    _, admin = users.new(admin=True)
    doc_a = upload(api, a, SECRET)
    assert api.get("/documents", headers=admin).json() == []
    assert api.delete(f"/documents/{doc_a}", headers=admin).status_code == 404
    r = ask(api, admin, "What is the confidential executive salary budget?")
    assert r.json()["sources"] == [] and "900000" not in r.text
    upload(api, admin)
    assert [d["filename"] for d in api.get("/documents", headers=admin).json()] == ["leave.txt"]
    assert [d["filename"] for d in api.get("/documents", headers=a).json()] == ["salary.txt"]


def test_every_route_answers_anonymous_callers_with_401_and_signed_in_ones_with_something_else(api, users):
    _, a = users.new()
    doc = upload(api, a)
    from tests.test_api_security import protected_routes

    for method, path in protected_routes(api.app):
        assert api.request(method, path, content=b"x").status_code == 401, (method, path)
    # signed in: the same routes now get past sign-in (they may still say 404 or 422 for the dummy input)
    for method, path in protected_routes(api.app):
        r = api.request(method, path.replace("00000000-0000-0000-0000-000000000000", doc) if method != "DELETE" else path, headers=a)
        assert r.status_code != 401, (method, path)


def test_a_valid_token_for_a_deleted_account_is_refused_not_a_500(api, users):
    uid, headers = users.new()
    users.remove(uid)
    assert api.get("/documents", headers=headers).json() == []  # nothing to read
    r = api.post("/documents/upload", files={"file": LEAVE}, headers=headers)
    assert r.status_code == 401 and r.json()["detail"] == "Sign in required."


def test_a_request_never_inherits_an_owner_it_did_not_prove(api, users):
    from app.database.owner import as_owner

    uid, _ = users.new()
    with as_owner(uid):                      # something in the process has an owner set...
        assert api.get("/documents").status_code == 401   # ...but a request without a token still has none


def test_uploads_are_stored_under_the_owner_and_removed_with_the_document(api, users):
    uid, a = users.new()
    doc = upload(api, a)
    path = get_settings().uploads_dir / uid / doc / "leave.txt"
    assert path.read_bytes() == LEAVE[1]
    api.delete(f"/documents/{doc}", headers=a)
    assert not path.exists()


def test_the_readiness_probe_reflects_the_database(api, monkeypatch):
    assert api.get("/health/ready").json() == {"status": "ready"}
    monkeypatch.setenv("DATABASE_URL", "postgresql://rag_api:pw@127.0.0.1:1/nope")
    monkeypatch.setenv("DB_CONNECT_TIMEOUT", "1")
    get_settings.cache_clear()
    r = api.get("/health/ready")
    assert r.status_code == 503 and r.json() == {"status": "not_ready"}
    assert api.get("/health/live").status_code == 200  # liveness does not depend on the database


def test_the_readiness_probe_notices_a_missing_schema(app_env, make_database, monkeypatch):
    from app.api.main import create_app

    monkeypatch.setenv("DATABASE_URL", make_database())  # reachable, but no migrations applied
    get_settings.cache_clear()
    with TestClient(create_app()) as c:
        assert c.get("/health/ready").status_code == 503
