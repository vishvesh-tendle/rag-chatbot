"""Errors shared by every storage backend."""


class EmbeddingModelMismatch(RuntimeError):
    """The stored vectors were built with a different embedding model than the one configured."""


class BackendNotAvailable(RuntimeError):
    """The configured STORAGE_BACKEND is not available in this build or environment."""


class OwnerRequired(RuntimeError):
    """A per-user backend was called with no signed-in user (set by the API in Phase 2)."""


class InvalidFilter(ValueError):
    """A metadata filter used a key or value type the backend does not accept."""
