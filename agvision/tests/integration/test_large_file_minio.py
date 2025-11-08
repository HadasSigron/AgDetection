# tests/integration/test_large_file_minio.py
"""
Large-object flow (>=1GB):
- Create a sparse file ~1.1GB
- Upload to artifacts bucket
- Download and verify size
Enable via E2E_LARGE=1 to avoid heavy I/O by default.
"""

from __future__ import annotations
import os
from pathlib import Path
import uuid
import pytest

from agvision.core.io.storage_service import upload_file, download_file, delete_object
from agvision.core.io.minio_service import ensure_bucket_exists

pytestmark = pytest.mark.integration

LARGE_ENABLED = os.getenv("E2E_LARGE", "0") in ("1","true","yes","on")

@pytest.mark.skipif(not LARGE_ENABLED, reason="Set E2E_LARGE=1 to enable large-file test")
def test_large_file_roundtrip(tmp_path: Path, s3_buckets):
    bucket = s3_buckets["artifacts"]
    ensure_bucket_exists(bucket)
    key = f"large/{uuid.uuid4().hex}/blob.bin"

    size = 1_100_000_000  # ~1.1GB
    src = tmp_path / "blob.bin"
    with open(src, "wb") as f:
        f.truncate(size)  # sparse file

    upload_file(bucket, key, src)
    dst = tmp_path / "blob.dl.bin"
    download_file(bucket, key, dst, skip_if_exists=False)
    assert dst.exists() and dst.stat().st_size == size

    delete_object(bucket, key)
