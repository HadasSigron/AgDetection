# -*- coding: utf-8 -*-
"""
ClassifierRunner — ONNX-only pipeline test (hermetic, robust).

Key idea:
- Patch the *method* core.convert.manager.ModelConverter.ensure_onnx so that
  it always returns a success report pointing to a real ONNX file we create.
  This is robust regardless of how the runner imports ModelConverter.
- Patch the runner's imported `load_classifier` symbol so we don't hit real loaders.

Assertions:
- Registry loader is called with the ONNX returned by the converter.
- Runner writes predictions.json with N rows and probs.
- RunnerResult contains expected metrics and artifacts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple
from types import SimpleNamespace

import pytest

from agvision.core.runners.classifier_runner import ClassifierRunner
from agvision.core.config import load_config_from_dict


# --------- Test doubles ---------

class DummyDataset:
    """Minimal classification dataset adapter exposing iter_samples()."""
    def __init__(self, items: List[Tuple[str, int]]):
        self._items = [{"id": i + 1, "path": p, "label": y} for i, (p, y) in enumerate(items)]

    def iter_samples(self):
        for s in self._items:
            yield s


class DummyClassifier:
    """
    ONNX-like classifier with batch API: predict_batch(paths) -> (preds, probs).
    preds: List[int], probs: List[List[float]].
    """
    def __init__(self, *, expect_imgsz: int, expect_device: str):
        self.expect_imgsz = int(expect_imgsz)
        self.expect_device = str(expect_device)
        self.calls: List[List[str]] = []

    def predict_batch(self, paths: List[str]):
        self.calls.append(list(paths))
        preds = [i % 2 for i, _ in enumerate(paths)]
        probs = [[1.0, 0.0] if p == 0 else [0.0, 1.0] for p in preds]
        return preds, probs


# --------- Config fixture ---------

@pytest.fixture
def cfg_tmp(tmp_path: Path):
    """
    Minimal valid AppConfig for ONNX classifier runner tests.
    IMPORTANT:
    - dataset.kind must use the schema enum: "classification_folder"
    - model.weights (not model.path) to satisfy the schema
    """
    d = {
        "task": "classification",
        "domain": "weeds",
        "benchmark_name": "demo",
        "paths": {"runs_root": tmp_path.as_posix()},
        "dataset": {
            "kind": "classification_folder",
            "root": tmp_path.as_posix(),
        },
        "model": {
            "format": "onnx",
            "weights": (tmp_path / "model.onnx").as_posix(),
            "imgsz": 224,
            "extra": {"return_probs": True},
        },
        "eval": {
            "device": "cpu",
            "batch_size": 3,
            "metrics": ["accuracy", "precision", "recall", "f1"],
            "params": {"average": "macro"},
        },
    }
    return load_config_from_dict(d)


# --------- The test ---------

def test_classifier_runner_onnx_inference(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cfg_tmp):
    # Arrange dataset of 5 samples (create files for cleanliness)
    items = [(str(tmp_path / f"img_{i}.jpg"), i % 2) for i in range(5)]
    for p, _ in items:
        Path(p).write_bytes(b"\x00")
    ds = DummyDataset(items)

    # Create a real on-disk ONNX file that our patched converter will "return"
    produced_onnx = tmp_path / "produced_model.onnx"
    produced_onnx.write_bytes(b"FAKE ONNX")

    # PATCH 1: Patch the runner's loader symbol (as imported inside the runner module)
    captured_args: Dict[str, Any] = {}

    def fake_load_classifier(args: Dict[str, Any]):
        captured_args.update(args)
        return DummyClassifier(expect_imgsz=args["imgsz"], expect_device=args["device"])

    monkeypatch.setattr("core.runners.classifier_runner.load_classifier", fake_load_classifier)

    # PATCH 2 (robust): Patch the *method* ensure_onnx on the ModelConverter class itself.
    # This works regardless of how the runner imports ModelConverter (module-level or inside function).
    def _ensure_onnx_stub(_self, _weights, **_kw):
        return SimpleNamespace(success=True, onnx=str(produced_onnx), exporter="dummy", warnings=[])

    monkeypatch.setattr("core.convert.manager.ModelConverter.ensure_onnx", _ensure_onnx_stub, raising=True)

    # Act
    runner = ClassifierRunner()
    result = runner.run(ds, cfg_tmp, cancel_token=None)

    # Assert — registry loader wiring
    assert captured_args["model_path"].endswith("produced_model.onnx"), \
        f"Runner should pass the ONNX produced by the converter (got: {captured_args.get('model_path')})"
    assert captured_args["device"] == "cpu"
    assert int(captured_args["imgsz"]) == 224
    assert captured_args["return_probs"] is True

    # Assert — result structure and metrics
    assert isinstance(result, dict) and "metrics" in result and "artifacts" in result
    for k in ("accuracy", "precision", "recall", "f1"):
        assert k in result["metrics"]

    # Assert — predictions.json with 5 rows (and probs)
    preds_path = Path(result["artifacts"]["predictions_json"])
    assert preds_path.exists()
    rows = json.loads(preds_path.read_text(encoding="utf-8"))
    assert isinstance(rows, list) and len(rows) == 5
    assert any("probs" in r for r in rows)

    # Assert — run dir exists
    out_dir = Path(result["artifacts"]["run_dir"])
    assert out_dir.exists() and out_dir.is_dir()
