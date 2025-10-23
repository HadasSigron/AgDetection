# tests/integration/test_dataset_resolver_minio.py
"""
Verify resolve_remote_to_local_root() downloads and extracts ZIP datasets from MinIO:
- Upload a tiny ZIP to DATASETS bucket under datasets/{name}/{ver}/dataset.zip
- Call resolver with 'remote': {'bucket','key'}
- Ensure files are extracted under cache/extracted/<name> and are readable
"""

from __future__ import annotations
import io
import os
import zipfile
from pathlib import Path
import pytest

from agvision.core.io.minio_integration import resolve_remote_to_local_root
from agvision.core.io.minio_service import ensure_bucket_exists
from agvision.core.io.storage_service import upload_file

pytestmark = pytest.mark.integration

def _make_tiny_zip(dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("dataset/train/img1.jpg", "x")
        zf.writestr("dataset/val/img2.jpg", "x")

def test_dataset_zip_resolver_minio(tmp_path: Path, s3_buckets):
    bucket = s3_buckets["datasets"]
    ensure_bucket_exists(bucket)

    ds_name, ver = "unit_tiny", "v1"
    key = f"datasets/{ds_name}/{ver}/dataset.zip"

    # create local zip and upload
    local_zip = tmp_path / "dataset.zip"
    _make_tiny_zip(local_zip)
    upload_file(bucket, key, local_zip)

    # resolve to local cache
    cache_dir = tmp_path / ".cache"
    local_root = resolve_remote_to_local_root(
        {"bucket": bucket, "key": key},
        cache_dir=cache_dir
    )
    root = Path(local_root)
    assert root.exists()
    # files should exist after extraction
    assert (root / "dataset/train/img1.jpg").exists()
    assert (root / "dataset/val/img2.jpg").exists()
