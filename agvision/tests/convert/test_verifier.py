# tests/convert/test_verifier.py
# -*- coding: utf-8 -*-
"""
Tests for Verifier smoke-run behavior with a stubbed ORT session.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from agvision.core.convert.verifier import Verifier


class DummyOrtSession:
    """ORT stub returning two outputs for predictability."""
    def __init__(self, path, providers=None):
        self._path = str(path)

    def get_inputs(self):
        return [type("In", (), {"name": "input"})()]

    def run(self, _, feeds):
        return [np.zeros((1, 10)), np.zeros((1, 5))]


@pytest.fixture(autouse=True)
def patch_onnxruntime(monkeypatch):
    monkeypatch.setattr("onnxruntime.InferenceSession", DummyOrtSession)
    yield


def test_smoke_run_returns_expected_keys(tmp_path: Path):
    fake_onnx = tmp_path / "model.onnx"
    fake_onnx.write_bytes(b"onnxcontent")
    v = Verifier()
    out = v.smoke_run(fake_onnx, imgsz=128)
    assert out["num_outputs"] == 2
    assert "output_shapes" in out
