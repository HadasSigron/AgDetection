# -*- coding: utf-8 -*-
"""
DetectorRunner — ONNX-only pipeline test (hermetic, robust).

Goals:
- Validate the runner's ONNX flow end-to-end WITHOUT real converters/runtimes/metrics.
- Ensure:
  * Runner calls the registry loader with the ONNX path returned by the converter.
  * Batch inference path (predict_batch) is used and COCO-style predictions are persisted.
  * predictions.json contains one entry per detection with the proper fields.
  * RunnerResult includes the requested metrics and artifacts.

Strategy:
- Monkeypatch the runner module's `_registry_load_detector` symbol to a dummy loader
  that returns a DummyDetector implementing predict_batch.
- Monkeypatch the runner module's `compute_metrics_from_config` symbol to fixed values.
- Monkeypatch `core.convert.manager.ModelConverter.ensure_onnx` to always "succeed" and
  return a real on-disk ONNX file we create in the test directory.

All code and comments are in English, as requested.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List
from types import SimpleNamespace

import pytest

from core.runners.detector_runner import DetectorRunner
from core.config import load_config_from_dict


# -----------------------------
# Test doubles (dataset + model)
# -----------------------------

class DummyDetDataset:
    """
    Minimal detection dataset exposing iter_samples(), each sample is:
      {"id": int, "path": str}
    """
    def __init__(self, n: int, root: Path):
        self._items: List[Dict[str, Any]] = []
        for i in range(n):
            img = root / f"img_{i+1}.jpg"
            img.write_bytes(b"\x00")  # actual content not used
            self._items.append({"id": i + 1, "path": str(img)})

    def iter_samples(self):
        for s in self._items:
            yield s


class DummyDetector:
    """
    ONNX-like detector with a batch API:
      predict_batch(paths: List[str]) -> List[List[tuple]]
    Returns a list (per image) of detections:
      (x1, y1, x2, y2, score, cls_id)
    """
    def predict_batch(self, paths: List[str]) -> List[List[tuple]]:
        outs: List[List[tuple]] = []
        for i, _ in enumerate(paths):
            # Deterministic: one detection per image
            x1, y1 = 10.0 + i, 20.0 + i
            x2, y2 = 110.0 + i, 120.0 + i
            score = 0.9
            cls_id = i % 2  # two classes: 0 / 1
            outs.append([(x1, y1, x2, y2, score, cls_id)])
        return outs


# -----------------------------
# Config fixture
# -----------------------------

@pytest.fixture
def cfg_tmp(tmp_path: Path):
    """
    Minimal valid AppConfig for ONNX detector runner tests.

    IMPORTANT:
    - dataset.kind must match the schema enum: "coco_detection" (or voc/yolo)
    - model.weights (not model.path) to satisfy the schema
    - thresholds via eval.params (runner reads from there)
    """
    d = {
        "task": "detection",
        "domain": "weeds",
        "benchmark_name": "demo",
        "paths": {"runs_root": tmp_path.as_posix()},
        "dataset": {
            "kind": "coco_detection",
            "root": tmp_path.as_posix(),
            # no class_map => identity mapping
        },
        "model": {
            "format": "onnx",
            "weights": (tmp_path / "detector.onnx").as_posix(),  # used for fallback/logging; loader is stubbed
            "imgsz": 640,
        },
        "eval": {
            "device": "cpu",
            "batch_size": 2,
            "metrics": ["map50", "map"],  # arbitrary example; we stub metrics anyway
            "params": {
                "conf_threshold": 0.25,
                "iou_threshold": 0.5,
            },
        },
    }
    return load_config_from_dict(d)


# -----------------------------
# The actual test
# -----------------------------

def test_detector_runner_onnx_inference(monkeypatch: pytest.MonkeyPatch, cfg_tmp, tmp_path: Path):
    """
    End-to-end ONNX-only test for DetectorRunner:
    - Stub the registry loader (`_registry_load_detector`) in the runner module.
    - Stub detection metrics on the runner module (compute_metrics_from_config).
    - Stub ModelConverter.ensure_onnx to always succeed and return a real ONNX path.
    - Run and assert outputs, metrics, and artifacts.
    """
    # Arrange: dataset of 4 samples
    ds = DummyDetDataset(n=4, root=tmp_path)

    # Prepare a real on-disk ONNX file that the patched converter will "return"
    produced_onnx = tmp_path / "detector_produced.onnx"
    produced_onnx.write_bytes(b"FAKE ONNX")

    # Capture the loader args for assertions
    captured_loader_args: Dict[str, Any] = {}

    def _dummy_loader(opts: Dict[str, Any]):
        # Save the exact options passed by the runner
        captured_loader_args.update(opts)
        # Return our dummy detector
        return DummyDetector()

    # PATCH 1: Patch the registry loader symbol as used *inside* the runner module
    monkeypatch.setattr("core.runners.detector_runner._registry_load_detector", _dummy_loader, raising=True)

    # PATCH 2: Stub metrics on the RUNNER MODULE so calls hit our stub (no real evaluation)
    monkeypatch.setattr(
        "core.runners.detector_runner.compute_metrics_from_config",
        lambda dataset, preds_path, img_ids, requested, strict=True: {"map50": 0.55, "map": 0.42},
        raising=True,
    )

    # PATCH 3: Robustly stub ONNX conversion (method) so conversion always "succeeds"
    monkeypatch.setattr(
        "core.convert.manager.ModelConverter.ensure_onnx",
        lambda _self, _weights, **_kw: SimpleNamespace(success=True, onnx=str(produced_onnx), exporter="dummy", warnings=[]),
        raising=True,
    )

    # Act
    runner = DetectorRunner()
    result = runner.run(ds, cfg_tmp, cancel_token=None)

    # Assert — registry loader wiring (ensure ONNX from converter is used)
    assert captured_loader_args["model_path"].endswith("detector_produced.onnx"), \
        f"Runner should pass the ONNX produced by the converter (got: {captured_loader_args.get('model_path')})"
    assert captured_loader_args["device"] == "cpu"
    assert int(captured_loader_args["imgsz"]) == 640
    assert float(captured_loader_args["conf_threshold"]) == 0.25
    assert float(captured_loader_args["iou_threshold"]) == 0.5

    # Assert — result structure and metrics
    assert isinstance(result, dict) and "metrics" in result and "artifacts" in result
    assert set(result["metrics"].keys()) == {"map50", "map"}

    # Assert — predictions.json exists and has one detection per image (4 total)
    preds_json = Path(result["artifacts"]["predictions_json"])
    assert preds_json.exists(), "predictions.json should be written by the runner"
    rows = json.loads(preds_json.read_text("utf-8"))
    assert isinstance(rows, list) and len(rows) == 4, "expected one detection per image"
    # Check minimal COCO fields existence
    for r in rows:
        assert "image_id" in r and "category_id" in r and "bbox" in r and "score" in r
        assert isinstance(r["bbox"], list) and len(r["bbox"]) == 4  # [x, y, w, h]

    # Assert — run directory exists
    out_dir = Path(result["artifacts"]["run_dir"])
    assert out_dir.exists() and out_dir.is_dir()
