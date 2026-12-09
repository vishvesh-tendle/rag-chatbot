"""Local persistent Chroma client (replaces the Supabase client from the diagram)."""
from functools import lru_cache

import chromadb

from app.config import get_settings


@lru_cache
def get_chroma() -> chromadb.api.ClientAPI:
    path = get_settings().chroma_dir
    path.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(path))
