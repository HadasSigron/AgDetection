# tests/integration/test_reconnect_backoff.py
"""
Simulate transient network failure on first upload and ensure client retries
with backoff, then succeeds. Also verify logging path is hit.
"""

from __future__ import annotations
import os
import uuid
import logging
from pathlib import Path
import pytest

from agvision.core.io.storage_service import upload_file, list_objects
from agvision.core.io import minio_service as ms
from agvision.core.io.minio_service import ensure_bucket_exists

pytestmark = pytest.mark.integration

def test_retry_upload_backoff(monkeypatch, caplog, tmp_path: Path, s3_buckets):
    bucket = s3_buckets["artifacts"]
    ensure_bucket_exists(bucket)
    key = f"retries/{uuid.uuid4().hex}/probe.txt"
    src = tmp_path / "probe.txt"
    src.write_text("hello", encoding="utf-8")

    real_upload_object = ms.upload_object
    calls = {"n": 0}

    def flaky_upload_object(b, k, p):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("simulated transient failure")
        return real_upload_object(b, k, p)

    monkeypatch.setattr(ms, "upload_object", flaky_upload_object)

    caplog.set_level(logging.WARNING)
    upload_file(bucket, key, src)  # should retry and succeed
    assert any(k == key for k in list_objects(bucket, "retries/"))
    # optional: check log mention
    assert any("retry" in rec.message.lower() or "transient" in rec.message.lower()
               for rec in caplog.records)
