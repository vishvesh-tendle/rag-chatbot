"""Chunk size / overlap settings (notebook 03)."""
from dataclasses import dataclass

from app.config import get_settings


@dataclass(frozen=True)
class ChunkConfig:
    chunk_size: int
    chunk_overlap: int

    def __post_init__(self):
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")


def default_config() -> ChunkConfig:
    s = get_settings()
    return ChunkConfig(s.chunk_size, s.chunk_overlap)


# The three presets compared in notebook 03.
PRESETS = {
    "small": ChunkConfig(200, 20),
    "medium": ChunkConfig(500, 50),
    "large": ChunkConfig(1000, 100),
}
