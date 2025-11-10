# tests/convert/test_manager.py

from __future__ import annotations
import json
from pathlib import Path
import numpy as np            # ← make sure numpy is imported
import pytest

import core.convert.manager as manager
from agvision.core.convert.manager import ModelConverter, ConversionReport
from agvision.core.convert import utils as utils_mod


class DummyHandler:
    """Exporter stub used by the manager after we patch discover_handlers."""
    name = "dummy"

    def can_handle(self, weights: Path) -> bool:
        return weights.suffix in (".pt", ".pth")

    def export(self, weights: Path, out: Path, **kwargs) -> Path:
        utils_mod.atomic_write_bytes(out, f"FAKE ONNX CONTENT for {weights.name}".encode("utf-8"))
        return out


class DummyOrtSession:
    """
    Stand-in for onnxruntime.InferenceSession that satisfies Verifier.smoke_run:
    - get_inputs() returns objects with a 'name' attribute
    - run(...) returns a list of numpy arrays (two outputs here)
    """
    def __init__(self, path, providers=None):
        self._path = str(path)
        self._providers = providers or []

    def get_inputs(self):
        # Return a minimal input object with .name
        return [type("In", (), {"name": "input"})()]

    def run(self, _output_names, feeds):
        # Two dummy outputs to make num_outputs == 2
        return [np.zeros((1, 10), dtype=np.float32),
                np.zeros((1, 5), dtype=np.float32)]


@pytest.fixture(autouse=True)
def patch_manager_symbols(monkeypatch):
    """
    Ensure the manager uses our DummyHandler and ORT stub.
    IMPORTANT: patch discover_handlers in the manager module itself.
    """
    monkeypatch.setattr(manager, "discover_handlers", lambda: [DummyHandler()])
    monkeypatch.setattr("onnxruntime.InferenceSession", DummyOrtSession)
    yield


@pytest.fixture
def tmp_weights(tmp_path: Path) -> Path:
    w = tmp_path / "model.pt"
    w.write_bytes(b"fakeweights")
    return w


@pytest.fixture
def converter() -> ModelConverter:
    return ModelConverter()


def test_successful_conversion_creates_report(tmp_path: Path, converter: ModelConverter, tmp_weights: Path):
    report = converter.ensure_onnx(weights=tmp_weights, imgsz=224, simplify=True)
    assert isinstance(report, ConversionReport)
    assert report.success is True, "Expected success=True when DummyHandler runs"
    assert report.onnx is not None and Path(report.onnx).exists()
    assert "FAKE ONNX CONTENT" in Path(report.onnx).read_text(encoding="utf-8")

    sidecar = Path(report.onnx + ".conversion.json")
    assert sidecar.exists()
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    assert payload["success"] is True
    assert payload["exporter"] == "dummy"


def test_reuse_existing_onnx_is_accepted(tmp_path: Path, converter: ModelConverter, tmp_weights: Path):
    onnx_file = tmp_weights.with_suffix(".onnx")
    onnx_file.write_bytes(b"not-a-real-onnx-but-ORT-is-stubbed")

    report = converter.ensure_onnx(weights=tmp_weights)
    assert report.success is True
    assert report.exporter == "existing"
    assert report.onnx is not None and Path(report.onnx).resolve() == onnx_file.resolve()
