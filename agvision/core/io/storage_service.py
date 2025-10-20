# core/io/storage_service.py
from __future__ import annotations
from pathlib import Path
from typing import List
import time
from botocore.exceptions import ClientError, EndpointConnectionError, ConnectionClosedError
from agvision.core.io.minio_service import ensure_bucket_exists, upload_object, download_object, iter_objects
from agvision.core.io.minio_service import _client as _s3_client

_MAX_RETRIES = 3
_BACKOFF_SEC = 1.0

def _with_retry(fn, *args, **kwargs):
    delay = _BACKOFF_SEC
    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            return fn(*args, **kwargs)
        except (EndpointConnectionError, ConnectionClosedError, ClientError):
            if attempt >= _MAX_RETRIES:
                raise
            time.sleep(delay)
            delay *= 2.0

def upload_file(bucket: str, key: str, path: str | Path) -> None:
    ensure_bucket_exists(bucket)
    _with_retry(upload_object, bucket, key, Path(path))

def download_file(bucket: str, key: str, dest: str | Path, skip_if_exists: bool = True) -> None:
    dest = Path(dest)
    if skip_if_exists and dest.exists():
        return
    _with_retry(download_object, bucket, key, dest)

def list_objects(bucket: str, prefix: str) -> List[str]:
    return [obj["Key"] for obj in _with_retry(iter_objects, bucket, prefix)]

def delete_object(bucket: str, key: str) -> None:
    s3 = _s3_client()
    _with_retry(s3.delete_object, Bucket=bucket, Key=key)
