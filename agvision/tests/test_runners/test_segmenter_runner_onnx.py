# -*- coding: utf-8 -*-
"""
SegmenterRunner — ONNX-only pipeline test (hermetic, robust).

Goals:
- Validate the runner's ONNX flow end-to-end WITHOUT invoking real runtimes or real metrics.
- Ensure:
  * Runner loads a segmenter via the registry loader when model.format == "onnx".
  * Batch inference path (predict_batch) is used and masks are persisted to disk.
  * predictions.json is created with one entry per sample and proper "mask" paths.
  * RunnerResult includes exactly the requested metrics and artifacts.

Strategy:
- Monkeypatch the runner's imported symbol `load_segmenter` to a DummySegmenter with a batch API.
- Monkeypatch the *runner module's* `compute_metrics_from_config` symbol (not the metrics module),
  so the call inside SegmenterRunner.run() hits our stub and never touches cv2.
- Monkeypatch ModelConverter.ensure_onnx method to always "succeed" and return a real on-disk ONNX path.
  This is robust regardless of how the runner imports ModelConverter.

All code and comments are in English, as requested.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List
from types import SimpleNamespace

import numpy as np
import pytest

from agvision.core.runners.segmenter_runner import SegmenterRunner
from agvision.core.config import load_config_from_dict


# -----------------------------
# Test doubles (dataset + model)
# -----------------------------

class DummySegDataset:
    """
    Minimal segmentation dataset that exposes iter_samples()
    and provides: id, path, mask_path (GT) for each sample.
    """
    def __init__(self, n: int, root: Path):
        self._items: List[Dict[str, Any]] = []
        for i in range(n):
            img = root / f"img_{i+1}.jpg"
            img.write_bytes(b"\x00")  # existence is enough
            gt = root / f"gt_{i+1}.png"
            gt.write_bytes(b"\x00")   # we stub metrics, so content is irrelevant
            self._items.append({"id": i + 1, "path": str(img), "mask_path": str(gt)})

    def iter_samples(self):
        for s in self._items:
            yield s


class DummySegmenter:
    """
    ONNX-like segmenter with a batch API:
      predict_batch(paths: List[str]) -> List[np.ndarray]
    Returns one mask per input (H,W) uint8 array.
    """
    def predict_batch(self, paths: List[str]) -> List[np.ndarray]:
        outs: List[np.ndarray] = []
        for i, _ in enumerate(paths):
            # Small deterministic mask: encode index parity as content (0/1)
            m = np.full((4, 5), fill_value=int(i % 2), dtype=np.uint8)
            outs.append(m)
        return outs


# -----------------------------
# Config fixture
# -----------------------------

@pytest.fixture
def cfg_tmp(tmp_path: Path):
    """
    Minimal valid AppConfig for ONNX segmentation runner tests.

    IMPORTANT:
    - dataset.kind must match the schema enum: "masks_segmentation"
    - model.weights (not model.path) to satisfy the schema
    """
    d = {
        "task": "segmentation",
        "domain": "weed",
        "benchmark_name": "demo",
        "paths": {"runs_root": tmp_path.as_posix()},
        "dataset": {"kind": "masks_segmentation", "root": tmp_path.as_posix()},
        "model": {
            "format": "onnx",
            "weights": (tmp_path / "segmenter.onnx").as_posix(),  # used for logging/fallback only
            "imgsz": 640,
            # thresholds can live here or in eval.params; runner merges sensibly
            "conf_threshold": 0.25,
            "iou_threshold": 0.5,
            "mask_threshold": 0.5,
        },
        "eval": {
            "device": "cpu",
            "batch_size": 2,
            "metrics": ["miou", "pixel_accuracy"],
            "params": {  # anything needed by metrics goes here; we stub metrics anyway
                "num_classes": 2
            },
        },
    }
    return load_config_from_dict(d)


# -----------------------------
# The actual test
# -----------------------------

def test_segmenter_runner_onnx_inference(monkeypatch: pytest.MonkeyPatch, cfg_tmp, tmp_path: Path):
    """
    End-to-end ONNX-only test for SegmenterRunner:
    - Stub the registry loader used INSIDE the runner module to return a dummy model.
    - Stub segmentation metrics on the runner module to return fixed values (no cv2).
    - Stub ModelConverter.ensure_onnx to always succeed and return a real ONNX path.
    - Run and assert outputs, metrics, and artifacts.
    """
    # Arrange: dataset of 3 samples under tmp_path
    ds = DummySegDataset(n=3, root=tmp_path)

    # Prepare a real on-disk ONNX file that the patched converter will "return"
    produced_onnx = tmp_path / "segmenter_produced.onnx"
    produced_onnx.write_bytes(b"FAKE ONNX")

    # PATCH 1: Patch the loader symbol AS IMPORTED INSIDE the runner module.
    # The runner does: `from agvision.core.models.registry import load_segmenter`
    monkeypatch.setattr("core.runners.segmenter_runner.load_segmenter", lambda _opts: DummySegmenter(), raising=True)

    # PATCH 2: Stub metrics on the RUNNER MODULE, so the call inside run() hits our stub.
    monkeypatch.setattr(
        "core.runners.segmenter_runner.compute_metrics_from_config",
        lambda y_true, y_pred, requested, params=None: {"miou": 0.5, "pixel_accuracy": 0.8},
        raising=True,
    )

    # PATCH 3: Robustly stub ONNX conversion regardless of import style.
    monkeypatch.setattr(
        "core.convert.manager.ModelConverter.ensure_onnx",
        lambda _self, _weights, **_kw: SimpleNamespace(success=True, onnx=str(produced_onnx), exporter="dummy", warnings=[]),
        raising=True,
    )

    # Act
    runner = SegmenterRunner()
    res = runner.run(ds, cfg_tmp, cancel_token=None)

    # Assert — result structure and requested metrics only
    assert isinstance(res, dict) and "metrics" in res and "artifacts" in res
    assert set(res["metrics"].keys()) == {"miou", "pixel_accuracy"}

    # Assert — predictions.json exists and has 3 entries with mask paths
    preds_json = Path(res["artifacts"]["predictions_json"])
    assert preds_json.exists(), "predictions.json should be written by the runner"
    preds = json.loads(preds_json.read_text("utf-8"))
    assert isinstance(preds, list) and len(preds) == 3
    assert all("mask" in row for row in preds), "each prediction row must include a 'mask' path"
    mask_paths = [Path(row["mask"]) for row in preds]
    assert all(p.exists() for p in mask_paths), "runner should persist masks to disk"

    # Assert — run directory exists
    out_dir = Path(res["artifacts"]["run_dir"])
    assert out_dir.exists() and out_dir.is_dir()
