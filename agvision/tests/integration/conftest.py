# tests/integration/conftest.py
"""
S3/MinIO fixtures for integration tests + tiny dataset/model fixtures.
Loaded in addition to tests/conftest.py at the parent directory.
"""

from __future__ import annotations
import os
import socket
from pathlib import Path
from typing import Dict, List
import pytest

from agvision.core.io.minio_service import ensure_bucket_exists
from agvision.core.io.storage_service import upload_file, download_file, list_objects, delete_object  # noqa: F401

DEFAULT_BUCKETS = {
    "models":   os.getenv("MODEL_BUCKET", "models"),
    "datasets": os.getenv("DATASETS_BUCKET", "datasets"),
    "artifacts": os.getenv("ARTIFACTS_BUCKET", "artifacts"),
    "metrics":  os.getenv("METRICS_BUCKET", "metrics"),
}

def _tcp_check(host: str, port: int, timeout: float = 1.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except Exception:
        return False

@pytest.fixture(scope="session", autouse=True)
def _require_s3_or_skip() -> None:
    endpoint = os.getenv("S3_ENDPOINT")
    if not endpoint:
        pytest.skip("S3_ENDPOINT not set; skipping S3 integration tests.")
    try:
        import urllib.parse as up
        url = up.urlparse(endpoint)
        host = url.hostname or "localhost"
        port = url.port or (443 if url.scheme == "https" else 80)
        if not _tcp_check(host, port):
            pytest.skip(f"S3 endpoint {endpoint} not reachable; skipping S3 integration tests.")
    except Exception:
        pass

@pytest.fixture(scope="session")
def s3_buckets() -> Dict[str, str]:
    for name in DEFAULT_BUCKETS.values():
        ensure_bucket_exists(name)
    return DEFAULT_BUCKETS.copy()

@pytest.fixture
def tmp_files(tmp_path: Path):
    f1 = tmp_path / "hello.txt"
    f1.write_text("hello", encoding="utf-8")
    f2 = tmp_path / "world.txt"
    f2.write_text("world", encoding="utf-8")
    return {"hello": f1, "world": f2}

# ----------------------- tiny dataset + dummy classifier (needed by tests) -----------------------

class _TinyClassificationDataset:
    """
    Minimal classification dataset adapter for tests.
    Yields dicts: { "id": int, "path": str, "label": int }.
    """
    def __init__(self, images: List[Path]) -> None:
        self._items = []
        for i, p in enumerate(images):
            if not p.exists():
                p.write_text("x", encoding="utf-8")
            self._items.append({"id": i + 1, "path": str(p), "label": int(i % 2)})

    def iter_samples(self):
        for s in self._items:
            yield s

class _DummyClassifier:
    """
    Minimal classifier that implements predict_batch(paths) -> (preds, probs).
    Always returns class 0 with a two-class probability vector.
    """
    def predict_batch(self, paths: List[str]):
        preds = [0 for _ in paths]
        probs = [[0.9, 0.1] for _ in paths]
        return preds, probs

@pytest.fixture
def tiny_classification_dataset(tmp_path: Path):
    img1 = tmp_path / "img1.jpg"
    img2 = tmp_path / "img2.jpg"
    img1.write_text("x", encoding="utf-8")
    img2.write_text("x", encoding="utf-8")
    return _TinyClassificationDataset([img1, img2])

@pytest.fixture
def dummy_classifier():
    return _DummyClassifier()
