"""Central settings. Everything is read once from `.env` (or real environment variables)
so every module sees the same models and chunk parameters."""
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BASE_DIR / ".env", extra="ignore")

    # --- LLM (answer generation) ---
    openai_api_key: str = ""
    # Leave empty for OpenAI. Set to a local server's OpenAI-compatible URL to run
    # fully offline, e.g. Ollama: http://localhost:11434/v1
    llm_base_url: str = ""
    chat_model: str = "gpt-5.4-nano"

    # --- Embeddings ---
    embedding_provider: str = "huggingface"  # "huggingface" (local) | "openai"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # --- Chunking and retrieval defaults (notebooks 03 and 05) ---
    chunk_size: int = Field(500, ge=50)
    chunk_overlap: int = Field(50, ge=0)
    top_k: int = Field(3, ge=1, le=20)
    similarity_threshold: float = Field(0.0, ge=-1.0, le=1.0)

    # --- Environment and storage backend ---
    # development | preview | production (APP_ENV). Later phases use it for error detail,
    # CORS and logging; it changes nothing yet.
    app_env: Literal["development", "preview", "production"] = "development"
    # "local"    = SQLite + files + ChromaDB under data_dir (default, no setup).
    # "postgres" = Postgres + pgvector (any Postgres, including a Supabase database);
    #              uploads still go to disk until Supabase Storage arrives in Phase 3.
    # "supabase" = Postgres + Supabase Storage; not available yet (Phase 3).
    storage_backend: Literal["local", "postgres", "supabase"] = "local"

    # --- Postgres backend ---
    # Connection string of the least-privileged `rag_api` role. On Supabase use the pooled
    # (transaction mode, port 6543) string. Never the `postgres` superuser.
    database_url: str = ""
    db_pool_max: int = Field(4, ge=1, le=20)      # per process; keep small on serverless
    db_connect_timeout: int = Field(10, ge=1, le=60)

    # --- Local storage ---
    data_dir: Path = BASE_DIR / "data"
    max_upload_mb: int = 20

    # --- Where the Streamlit UI finds the API ---
    api_url: str = "http://localhost:8000"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "app.db"


@lru_cache
def get_settings() -> Settings:
    return Settings()
