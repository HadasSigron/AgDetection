# tests/test_io/test_storage_service.py
"""
Integration tests for storage_service with an S3-compatible backend (MinIO).
Focus: upload_file, download_file, list_objects, delete_object.
"""

from __future__ import annotations
import os
from pathlib import Path
import uuid

import pytest

from agvision.core.io.storage_service import upload_file, download_file, list_objects, delete_object
from agvision.core.io.minio_service import ensure_bucket_exists

@pytest.mark.integration
def test_upload_list_download_delete_roundtrip(tmp_files, s3_buckets, tmp_path: Path):
    bucket = s3_buckets["artifacts"]
    ensure_bucket_exists(bucket)

    run_prefix = f"tests/storage/{uuid.uuid4().hex}"
    key_hello = f"{run_prefix}/hello.txt"
    key_world = f"{run_prefix}/world.txt"

    # Upload
    upload_file(bucket, key_hello, tmp_files["hello"])
    upload_file(bucket, key_world, tmp_files["world"])

    # List
    keys = list_objects(bucket, f"{run_prefix}/")
    assert key_hello in keys
    assert key_world in keys

    # Download
    dst_hello = tmp_path / "dl_hello.txt"
    dst_world = tmp_path / "dl_world.txt"
    download_file(bucket, key_hello, dst_hello, skip_if_exists=False)
    download_file(bucket, key_world, dst_world, skip_if_exists=False)

    assert dst_hello.read_text(encoding="utf-8") == "hello"
    assert dst_world.read_text(encoding="utf-8") == "world"

    # Delete
    delete_object(bucket, key_hello)
    delete_object(bucket, key_world)
    keys_after = list_objects(bucket, f"{run_prefix}/")
    assert key_hello not in keys_after
    assert key_world not in keys_after
