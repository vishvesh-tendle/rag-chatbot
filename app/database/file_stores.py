"""Where original uploads are kept.

`DiskFileStore` writes under a root folder and is for development and tests. Phase 3 adds a
Supabase Storage store with the same methods; the document row only keeps `storage_path`.
"""
import shutil
from pathlib import Path


class DiskFileStore:
    def __init__(self, root: Path):
        self.root = Path(root)

    def _resolve(self, storage_path: str) -> Path:
        path = (self.root / storage_path).resolve()
        if self.root.resolve() not in path.parents:
            raise ValueError("storage_path escapes the upload folder")
        return path

    def put(self, storage_path: str, data: bytes) -> None:
        path = self._resolve(storage_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def get(self, storage_path: str) -> bytes:
        return self._resolve(storage_path).read_bytes()

    def delete_prefix(self, prefix: str) -> None:
        shutil.rmtree(self._resolve(prefix), ignore_errors=True)
