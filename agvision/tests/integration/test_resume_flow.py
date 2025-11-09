# tests/test_runners/test_resume_flow.py
"""
Tests the resume helper logic used by runners:
parsing 'artifacts/{run_id}/.../overlay_<id>.png' into a completed ID set.
"""

from __future__ import annotations
import os
import types
import importlib
import pytest

def _import_classifier_runner():
    # Import once; adjust path if your module lives elsewhere
    mod = importlib.import_module("agvision.core.runners.classifier_runner")
    return mod

@pytest.mark.unit
def test_resume_completed_ids_parsing(monkeypatch):
    mod = _import_classifier_runner()

    # Fake S3 listing for a given run_id
    run_id = "20250101_120000"
    fake_keys = [
        f"artifacts/{run_id}/0/overlay_1.png",
        f"artifacts/{run_id}/0/overlay_2.png",
        f"artifacts/{run_id}/1/overlay_42.png",
        f"artifacts/{run_id}/misc/readme.txt",  # should be ignored
    ]

    # Monkeypatch list_objects used by the helper
    def _fake_list_objects(bucket: str, prefix: str):
        assert prefix == f"artifacts/{run_id}/"
        return list(fake_keys)

    monkeypatch.setenv("ARTIFACTS_BUCKET", "artifacts")
    monkeypatch.setattr(mod, "list_objects", _fake_list_objects)

    done = mod._list_completed_image_ids(run_id)
    assert done == {1, 2, 42}
