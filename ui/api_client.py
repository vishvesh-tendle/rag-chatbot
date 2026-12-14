"""Thin client the Streamlit UI uses to call the FastAPI backend."""
import os

import httpx
from dotenv import load_dotenv

load_dotenv()

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
TIMEOUT = httpx.Timeout(300.0)  # first request loads the embedding model; local LLMs can be slow


class ApiError(RuntimeError):
    """An error message from the backend that is safe to show to the user."""


def _raise_for_status(r: httpx.Response) -> None:
    if r.is_success:
        return
    try:
        detail = r.json().get("detail", r.text)
    except Exception:
        detail = r.text
    if isinstance(detail, list):  # validation errors: a list of {"loc": [...], "msg": "..."}
        detail = "; ".join(f"{'.'.join(str(x) for x in d.get('loc', [])[1:])}: {d.get('msg', 'invalid')}" for d in detail)
    raise ApiError(str(detail))


def health() -> dict:
    r = httpx.get(f"{API_URL}/health", timeout=10)
    _raise_for_status(r)
    return r.json()


def ask(question: str, top_k: int, threshold: float) -> dict:
    r = httpx.post(
        f"{API_URL}/chat",
        json={"question": question, "top_k": top_k, "threshold": threshold},
        timeout=TIMEOUT,
    )
    _raise_for_status(r)
    return r.json()


def upload(name: str, data: bytes, chunk_size: int, chunk_overlap: int) -> dict:
    r = httpx.post(
        f"{API_URL}/documents/upload",
        files={"file": (name, data)},
        data={"chunk_size": chunk_size, "chunk_overlap": chunk_overlap},
        timeout=TIMEOUT,
    )
    _raise_for_status(r)
    return r.json()


def list_documents() -> list[dict]:
    r = httpx.get(f"{API_URL}/documents", timeout=30)
    _raise_for_status(r)
    return r.json()


def delete_document(doc_id: str) -> None:
    r = httpx.delete(f"{API_URL}/documents/{doc_id}", timeout=30)
    _raise_for_status(r)
