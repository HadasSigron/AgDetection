# core/convert/utils.py
from __future__ import annotations
import hashlib
from pathlib import Path
import time
import os
from typing import Optional, List, Dict, Tuple, Any

def compute_file_hash(p: Path, chunk_size: int = 1 << 20) -> str:
    """SHA256 of a file (streaming)."""
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()

def atomic_write_bytes(target: Path, data: bytes, mode: int = 0o644) -> None:
    """
    Atomically write bytes to target path: write to temp file and rename.
    Ensures target parent exists.
    """
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + f".tmp.{int(time.time()*1000)}")
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, target)
    os.chmod(target, mode)

class FileLock:
    """
    Simple filesystem lock based on creating a .lock file with O_EXCL.
    Note: cooperative lock — works across processes on same FS.
    """
    def __init__(self, path: Path):
        self.lockfile = Path(str(path) + ".lock")
        self._fd = None

    def acquire(self) -> None:
        import os
        flags = os.O_CREAT | os.O_EXCL | os.O_RDWR
        try:
            self._fd = os.open(str(self.lockfile), flags)
            os.write(self._fd, str(os.getpid()).encode())
        except FileExistsError:
            raise RuntimeError(f"Lock file exists: {self.lockfile}")

    def release(self) -> None:
        import os
        try:
            if self._fd is not None:
                os.close(self._fd)
                self._fd = None
            if self.lockfile.exists():
                self.lockfile.unlink()
        except Exception:
            pass

    def __enter__(self) -> "FileLock":
        self.acquire()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()
