# tests/integration/test_runner_fullflow_classifier.py
"""
End-to-end runner flow with resume:
- Upload dummy model to models/{name}/{ver}/model.onnx
- Configure runner to auto-download weights if local file is missing
- Run tiny dataset with a dummy classifier (monkeypatched loader)
- Ensure overlays (resume markers) + metrics uploaded
- Abort mid-run -> second run resumes and completes
"""

from __future__ import annotations
import os
import uuid
import json
import importlib
from pathlib import Path
import pytest

from agvision.core.io.storage_service import upload_file, list_objects
from agvision.core.io.minio_service import ensure_bucket_exists

pytestmark = pytest.mark.integration

def _import_classifier_runner():
    return importlib.import_module("agvision.core.runners.classifier_runner")

class _TinyDS:
    def __init__(self, root: Path, n=6):
        self.items = []
        root.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            p = root / f"{i:03d}.jpg"
            p.write_text("x", encoding="utf-8")
            self.items.append({"id": i, "path": str(p), "label": i % 2})
    def iter_samples(self):
        yield from self.items

class _DummyModel:
    def predict_batch(self, paths):
        return [0 for _ in paths], [[1.0, 0.0] for _ in paths]

class _Cfg:
    def __init__(self, runs_root: Path, model_path: Path):
        self.task = type("T", (), {"value": "Classification"})()
        self.domain = "weeds"
        self.benchmark_name = "fullflow_cls_e2e"
        self.dataset = type("DS", (), {"input_size": 224})()
        self.eval = type("E", (), {"device": "cpu", "batch_size": 2, "params": {}, "metrics": ["accuracy"]})()
        self.outputs = type("O", (), {"root_dir": runs_root})()
        self.paths = type("P", (), {"runs_root": runs_root})()
        self.model = type("M", (), {
            "format": _import_classifier_runner().ModelFormat.onnx,
            "weights": model_path,
            "name": "dummy_cls",
            "version": "v1",
            "extra": {},
        })()

@pytest.mark.integration
def test_full_flow_with_resume(monkeypatch, tmp_path: Path, s3_buckets):
    mod = _import_classifier_runner()

    # Ensure buckets exist and upload dummy model to S3
    m_bucket = s3_buckets["models"]
    ensure_bucket_exists(m_bucket)
    s3_key = "models/dummy_cls/v1/model.onnx"
    # The runner will download to cfg.model.weights if missing
    s3_src_local = tmp_path / "remote_model.onnx"
    s3_src_local.write_text("weights", encoding="utf-8")
    upload_file(m_bucket, s3_key, s3_src_local)

    runs_root = tmp_path / "runs"
    local_weights_target = tmp_path / "weights" / "model.onnx"  # does not exist yet
    cfg = _Cfg(runs_root, local_weights_target)

    # Monkeypatch loader to avoid real inference engine
    monkeypatch.setattr(mod, "_load_classifier", lambda _cfg: _DummyModel())
    monkeypatch.setattr(mod, "_load_classifier_with_onnx", lambda _cfg: _DummyModel())

    # ENV for buckets + resume + pre-run model download
    os.environ["RESUME_ENABLED"] = "true"
    os.environ["MODEL_BUCKET"] = m_bucket
    os.environ["ARTIFACTS_UPLOAD_ENABLED"] = "true"
    os.environ["ARTIFACTS_BUCKET"] = s3_buckets["artifacts"]
    os.environ["ARTIFACTS_PREFIX"] = "agvision"
    os.environ["METRICS_BUCKET"] = s3_buckets["metrics"]

    ds = _TinyDS(tmp_path / "ds", n=6)
    runner = mod.ClassifierRunner()

    # Abort after first flush to simulate partial run
    processed_batches = {"n": 0}
    real_flush = runner._flush_batch

    def flush_then_abort(*args, **kwargs):
        real_flush(*args, **kwargs)
        processed_batches["n"] += 1
        if processed_batches["n"] >= 1:
            raise SystemExit("simulate abort after first batch")

    monkeypatch.setattr(runner, "_flush_batch", flush_then_abort)
    try:
        runner.run(ds, cfg, cancel_token=None)
    except SystemExit:
        pass

    # Weights should have been downloaded locally pre-run
    assert local_weights_target.exists()

    # Find run_dir and run_id
    run_dirs = sorted((runs_root / "Classification" / "weeds" / "fullflow_cls_e2e").glob("*"))
    assert run_dirs
    run_dir = run_dirs[-1]
    run_id = run_dir.name

    # Overlays/markers should be present in S3 (modern layout)
    kprefix = f"{os.getenv('ARTIFACTS_PREFIX','agvision')}/Classification/weeds/fullflow_cls_e2e/{run_id}/overlays/"
    keys = list_objects(s3_buckets["artifacts"], kprefix)
    assert len(keys) > 0, "Expected uploaded markers under overlays/"

    # Run again without abort -> should resume and complete
    monkeypatch.setattr(runner, "_flush_batch", real_flush)
    result = runner.run(ds, cfg, cancel_token=None)
    # metrics uploaded
    mkeys = list_objects(s3_buckets["metrics"], f"metrics/{run_id}/")
    assert any(k.endswith("/metrics.json") for k in mkeys)
    assert any(k.endswith("/report.csv") for k in mkeys)
