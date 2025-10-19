"""
Minimal MinIO service wrapper using the official `minio` Python SDK.

Public API:
    MinioService.upload_file(bucket, key, path)
    MinioService.download_file(bucket, key, dest, skip_if_exists=True)
    MinioService.list_objects(bucket, prefix) -> list[str]
    MinioService.delete_object(bucket, key)
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import List
import tempfile
import shutil
import time

from minio import Minio
from minio.error import S3Error

from .minio_config import MinioConfig, load_minio_config

def _build_client(cfg: MinioConfig) -> Minio:
    """
    Build a Minio client from config. We strip scheme from endpoint as the SDK
    expects host:port and a separate `secure` flag.
    """
    endpoint = cfg.endpoint.replace("http://", "").replace("https://", "")
    return Minio(
        endpoint=endpoint,
        access_key=cfg.access_key,
        secret_key=cfg.secret_key,
        secure=cfg.secure,
        region=cfg.region or None,
    )

@dataclass
class MinioService:
    """
    Thin convenience wrapper around MinIO SDK with tiny retry semantics and
    atomic downloads to prevent partial files on failure.
    """
    cfg: MinioConfig = load_minio_config()
    _client: Minio | None = None

    def __post_init__(self) -> None:
        self._client = _build_client(self.cfg)

    # ---------------------- internal helpers -----------------------
    def _retry(self, fn, *args, **kwargs):
        """
        Retry a MinIO operation on transient S3Error with exponential backoff.
        """
        attempts = kwargs.pop("_attempts", 6)
        base_delay = kwargs.pop("_delay", 0.4)
        last_exc = None
        for i in range(attempts):
            try:
                return fn(*args, **kwargs)
            except S3Error as e:
                last_exc = e
                time.sleep(base_delay * (2 ** i))
        raise RuntimeError(f"MinIO operation failed after {attempts} attempts: {last_exc}") from last_exc

    # --------------------------- API --------------------------------
    def upload_file(self, bucket: str, key: str, path: str | Path) -> None:
        """
        Upload a local file to minio://bucket/key.
        """
        p = Path(path).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Local file not found: {p}")
        self._retry(self._client.fput_object, bucket, key, str(p))

    def download_file(self, bucket: str, key: str, dest: str | Path, skip_if_exists: bool = True) -> Path:
        """
        Download minio://bucket/key to local `dest`.
        If `skip_if_exists` is True and `dest` exists with size>0, returns immediately.
        """
        d = Path(dest).resolve()
        d.parent.mkdir(parents=True, exist_ok=True)
        if skip_if_exists and d.exists() and d.stat().st_size > 0:
            return d

        with tempfile.NamedTemporaryFile(dir=str(d.parent), delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            self._retry(self._client.fget_object, bucket, key, str(tmp_path))
            shutil.move(str(tmp_path), str(d))  # atomic move
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        return d

    def list_objects(self, bucket: str, prefix: str) -> List[str]:
        """
        List object keys under a given prefix (recursive).
        """
        keys: List[str] = []
        for obj in self._retry(self._client.list_objects, bucket, prefix=prefix, recursive=True):
            keys.append(obj.object_name)
        return keys

    def delete_object(self, bucket: str, key: str) -> None:
        """
        Delete minio://bucket/key (best-effort; ignores not-found).
        """
        try:
            self._retry(self._client.remove_object, bucket, key)
        except Exception:
            pass
