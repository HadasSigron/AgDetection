# tests/integration/test_legacy_artifacts_prefix.py
"""
If legacy key convention is enabled (dual-write), verify that overlays appear under:
artifacts/{run_id}/{batch_id}/overlay_{image_id}.png
"""

from __future__ import annotations
import os
import importlib
from pathlib import Path
import pytest

from agvision.core.io.storage_service import list_objects

pytestmark = pytest.mark.integration

def _import_classifier_runner():
    return importlib.import_module("agvision.core.runners.classifier_runner")

@pytest.mark.integration
def test_legacy_overlay_keys_exist_if_enabled(tmp_path: Path, monkeypatch, s3_buckets):
    # This test assumes your runner writes both modern and legacy overlays.
    mod = _import_classifier_runner()

    # Minimal cfg (weights file exists)
    weights = tmp_path / "dummy.onnx"
    weights.write_text("w", encoding="utf-8")
    cfg = type("C", (), {})()
    cfg.task = type("T", (), {"value": "Classification"})()
    cfg.domain = "weeds"
    cfg.benchmark_name = "legacy_check"
    cfg.dataset = type("DS", (), {"input_size": 224})()
    cfg.eval = type("E", (), {"device": "cpu", "batch_size": 2, "params": {}, "metrics": ["accuracy"]})()
    cfg.outputs = type("O", (), {"root_dir": tmp_path / "runs"})()
    cfg.paths = type("P", (), {"runs_root": cfg.outputs.root_dir})()
    cfg.model = type("M", (), {
        "format": mod.ModelFormat.onnx,
        "weights": weights,
        "name": "dummy_cls",
        "version": "v1",
        "extra": {},
    })()

    # Tiny dataset of 2 samples
    ds = type("DSrc", (), {"iter_samples": lambda self: iter([
        {"id": 1, "path": str(tmp_path / "1.jpg"), "label": 0},
        {"id": 2, "path": str(tmp_path / "2.jpg"), "label": 1},
    ])})()
    (tmp_path / "1.jpg").write_text("x", encoding="utf-8")
    (tmp_path / "2.jpg").write_text("x", encoding="utf-8")

    # Monkeypatch model loader
    class _Dummy:
        def predict_batch(self, paths):
            return [0, 1], [[1,0],[0,1]]
    monkeypatch.setattr(mod, "_load_classifier_with_onnx", lambda _cfg: _Dummy())

    os.environ["ARTIFACTS_BUCKET"] = s3_buckets["artifacts"]
    os.environ["METRICS_BUCKET"] = s3_buckets["metrics"]
    os.environ["RESUME_ENABLED"] = "true"

    runner = mod.ClassifierRunner()
    res = runner.run(ds, cfg, None)
    run_dir = Path(res["artifacts"]["run_dir"])
    run_id = run_dir.name

    # Expect legacy overlays under artifacts/{run_id}/...
    keys = list_objects(s3_buckets["artifacts"], f"artifacts/{run_id}/")
    assert any(k.endswith("/overlay_1.png") for k in keys) or any("overlay_1.png" in k for k in keys)
