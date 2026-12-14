"""Errors shared by every storage backend."""


class EmbeddingModelMismatch(RuntimeError):
    """The stored vectors were built with a different embedding model than the one configured."""


class BackendNotAvailable(RuntimeError):
    """The configured STORAGE_BACKEND is not available in this build or environment."""
