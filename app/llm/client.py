"""The only module that talks to model providers.

Everything else asks for "the embedding model" or "the chat model", so swapping providers
is a change in this file (or in `.env`).
"""
import os
from functools import lru_cache

# Notebook 01 fix: keep Transformers on PyTorch and never load TensorFlow/Keras.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")

from langchain_core.embeddings import Embeddings  # noqa: E402
from langchain_openai import ChatOpenAI  # noqa: E402

from app.config import get_settings  # noqa: E402


class LLMNotConfigured(RuntimeError):
    """Raised when no API key (or local server) is configured for answer generation."""


class EmbeddingModelUnavailable(RuntimeError):
    """Raised when the embedding model can't be loaded (missing package, no download, no key)."""


@lru_cache
def get_embedding_model() -> Embeddings:
    s = get_settings()
    try:
        if s.embedding_provider == "openai":
            from langchain_openai import OpenAIEmbeddings

            return OpenAIEmbeddings(model=s.embedding_model, api_key=s.openai_api_key or None)

        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(
            model_name=s.embedding_model,
            # Normalised vectors make cosine similarity a plain dot product.
            encode_kwargs={"normalize_embeddings": True},
        )
    except Exception as exc:
        hint = (
            "The first run downloads the model, so it needs internet access once."
            if s.embedding_provider == "huggingface"
            else "Check OPENAI_API_KEY."
        )
        raise EmbeddingModelUnavailable(
            f"Could not load embedding model '{s.embedding_model}' ({s.embedding_provider}): "
            f"{exc} {hint}"
        ) from exc


@lru_cache
def get_chat_model() -> ChatOpenAI:
    s = get_settings()
    if not s.openai_api_key and not s.llm_base_url:
        raise LLMNotConfigured(
            "No LLM configured. Set OPENAI_API_KEY in .env, or set LLM_BASE_URL to a local "
            "OpenAI-compatible server such as Ollama (http://localhost:11434/v1)."
        )
    kwargs = {"model": s.chat_model, "temperature": 0}
    if s.llm_base_url:
        kwargs["base_url"] = s.llm_base_url
    # Local servers ignore the key but the client requires a non-empty one.
    kwargs["api_key"] = s.openai_api_key or "not-needed"
    return ChatOpenAI(**kwargs)


def llm_configured() -> bool:
    s = get_settings()
    return bool(s.openai_api_key or s.llm_base_url)
