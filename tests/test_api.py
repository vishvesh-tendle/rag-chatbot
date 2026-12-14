import pytest
from fastapi.testclient import TestClient

from tests.conftest import SAMPLE_DIR, make_docx, make_pdf


@pytest.fixture
def api():
    from app.api.main import app

    with TestClient(app) as client:  # runs the lifespan (creates data dirs and the table)
        yield client


def _upload(api, name, data, **form):
    return api.post("/documents/upload", files={"file": (name, data)}, data=form)


def test_health_reports_defaults_and_status(api):
    h = api.get("/health").json()
    assert h["status"] == "ok" and h["storage"] == "ok"
    assert h["documents"] == 0 and h["chunks"] == 0
    assert h["llm_configured"] is True
    assert h["defaults"] == {"top_k": 3, "threshold": 0.0, "chunk_size": 500, "chunk_overlap": 50}


def test_upload_chat_and_delete_round_trip(api):
    path = SAMPLE_DIR / "leave_policy.txt"
    r = _upload(api, path.name, path.read_bytes())
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["filename"] == "leave_policy.txt" and body["chunks_created"] >= 1

    docs = api.get("/documents").json()
    assert [d["filename"] for d in docs] == ["leave_policy.txt"]
    assert docs[0]["chunk_count"] == body["chunks_created"]

    chat = api.post("/chat", json={"question": "How many days of paid annual leave?"})
    assert chat.status_code == 200
    data = chat.json()
    assert "24 days" in data["answer"]
    assert data["sources"][0]["metadata"]["source"] == "leave_policy.txt"
    assert data["sources"][0]["similarity"] > 0

    assert api.delete(f"/documents/{body['document_id']}").status_code == 200
    assert api.get("/documents").json() == []
    assert api.get("/health").json()["chunks"] == 0
    assert api.delete(f"/documents/{body['document_id']}").status_code == 404


def test_chat_with_nothing_indexed_says_it_does_not_know(api):
    data = api.post("/chat", json={"question": "Anything?"}).json()
    assert data["answer"].startswith("I don't know") and data["sources"] == []


def test_chat_top_k_and_filter_overrides(api):
    for p in sorted(SAMPLE_DIR.glob("*.txt")):
        assert _upload(api, p.name, p.read_bytes()).status_code == 200
    res = api.post("/chat", json={"question": "employees policy", "top_k": 5, "threshold": -1,
                                  "filter": {"source": "travel_policy.txt"}}).json()
    assert res["sources"] and {s["metadata"]["source"] for s in res["sources"]} == {"travel_policy.txt"}


def test_custom_chunk_size_changes_chunk_count(api):
    text = ("Sentence number one about leave policy. " * 40).encode()
    small = _upload(api, "small.txt", text, chunk_size="100", chunk_overlap="0").json()
    large = _upload(api, "large.txt", text, chunk_size="1000", chunk_overlap="0").json()
    assert small["chunks_created"] > large["chunks_created"]


@pytest.mark.parametrize(
    "name,data,expected",
    [
        ("program.exe", b"MZ", 400),
        ("empty.txt", b"", 400),
        ("blank.txt", b"   \n  ", 400),
    ],
)
def test_bad_uploads_are_rejected(api, name, data, expected):
    assert _upload(api, name, data).status_code == expected


def test_invalid_overlap_is_a_400_not_a_500(api):
    r = _upload(api, "a.txt", b"some text here", chunk_size="100", chunk_overlap="100")
    assert r.status_code == 400


def test_oversized_upload_is_rejected(api, monkeypatch):
    from app.config import get_settings

    monkeypatch.setenv("MAX_UPLOAD_MB", "1")
    get_settings.cache_clear()
    assert _upload(api, "big.txt", b"a" * (2 * 1024 * 1024)).status_code == 413


def test_pdf_docx_and_csv_uploads_work(api):
    assert _upload(api, "r.pdf", make_pdf(["Quarterly revenue grew by twelve percent"])).status_code == 200
    assert _upload(api, "p.docx", make_docx(["Refunds are issued within fourteen days"])).status_code == 200
    assert _upload(api, "c.csv", b"product,team\nAnalytics Pro,Analytics\n").status_code == 200

    pdf_hit = api.post("/chat", json={"question": "revenue grew percent", "top_k": 1}).json()
    assert pdf_hit["sources"][0]["metadata"]["source"] == "r.pdf"
    assert pdf_hit["sources"][0]["metadata"]["page"] == 1


def test_missing_llm_configuration_is_a_clear_503(api, monkeypatch):
    from app.llm import client

    _upload(api, "a.txt", b"Employees receive 24 days of leave.")

    def not_configured():
        raise client.LLMNotConfigured("No LLM configured.")

    monkeypatch.setattr(client, "get_chat_model", not_configured)
    r = api.post("/chat", json={"question": "How many days of leave?"})
    assert r.status_code == 503 and "No LLM configured" in r.json()["detail"]


def test_embedding_model_unavailable_is_a_clear_503_and_nothing_is_half_saved(api, monkeypatch):
    from app.llm import client

    def unavailable():
        raise client.EmbeddingModelUnavailable("Could not load embedding model 'x'.")

    monkeypatch.setattr(client, "get_embedding_model", unavailable)

    r = _upload(api, "a.txt", b"Employees receive 24 days of leave.")
    assert r.status_code == 503 and "Could not load embedding model" in r.json()["detail"]
    assert api.get("/documents").json() == []  # the failed upload was rolled back

    assert api.post("/chat", json={"question": "hi"}).status_code == 503


def test_changed_embedding_model_is_a_409_with_instructions(api, monkeypatch):
    from app.config import get_settings

    path = SAMPLE_DIR / "leave_policy.txt"
    assert _upload(api, path.name, path.read_bytes()).status_code == 200

    monkeypatch.setenv("EMBEDDING_MODEL", "a-different-model")
    get_settings.cache_clear()

    r = api.post("/chat", json={"question": "annual leave"})
    assert r.status_code == 409 and "create_embeddings" in r.json()["detail"]


def test_uploaded_filename_cannot_escape_the_uploads_folder(api):
    from app.config import get_settings

    r = _upload(api, "../../evil.txt", b"harmless text content")
    assert r.status_code == 200
    stored = list(get_settings().uploads_dir.rglob("evil.txt"))
    assert len(stored) == 1 and get_settings().uploads_dir in stored[0].parents


def test_llm_provider_errors_are_clear_502s(api, monkeypatch):
    import httpx
    from openai import APIConnectionError, AuthenticationError

    from app.rag import rag_pipeline

    path = SAMPLE_DIR / "leave_policy.txt"
    assert _upload(api, path.name, path.read_bytes()).status_code == 200
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")

    def bad_key(*a, **k):
        raise AuthenticationError("bad key", response=httpx.Response(401, request=request), body=None)

    monkeypatch.setattr(rag_pipeline, "answer", bad_key)
    from app.services import chat_service

    monkeypatch.setattr(chat_service, "answer", bad_key)
    r = api.post("/chat", json={"question": "How many days of paid annual leave?"})
    assert r.status_code == 502 and "OPENAI_API_KEY" in r.json()["detail"]

    def no_server(*a, **k):
        raise APIConnectionError(request=request)

    monkeypatch.setattr(chat_service, "answer", no_server)
    r = api.post("/chat", json={"question": "How many days of paid annual leave?"})
    assert r.status_code == 502 and "Ollama" in r.json()["detail"]


def test_placeholder_api_key_counts_as_not_configured(monkeypatch):
    from app.llm import client

    monkeypatch.setattr(client, "get_settings", lambda: type("S", (), {"openai_api_key": "sk-...", "llm_base_url": ""})())
    assert client.llm_configured() is False
