# tests/integration/test_metrics_upload.py
"""
End-to-end smoke test for ClassifierRunner:
- monkeypatch the model loader to return a dummy classifier
- run a tiny dataset
- verify metrics.json exists locally AND was uploaded to S3 under metrics/{run_id}/metrics.json
"""

from __future__ import annotations
import os
from pathlib import Path
import json
import importlib
import pytest

from agvision.core.io.storage_service import list_objects, download_file


def _import_classifier_runner():
    # Import target module under test (brings ModelFormat, runner, etc.)
    return importlib.import_module("agvision.core.runners.classifier_runner")


# ---------------------- Minimal duck-typed config objects ----------------------

class _CfgEval:
    """Minimal eval block with required fields the runner reads."""
    def __init__(self, batch_size: int = 2):
        self.batch_size = batch_size
        self.params = {}          # no predictions_json, so we do inference path
        self.metrics = ["accuracy"]  # minimal non-empty metrics list
        self.device = "cpu"


class _CfgModel:
    """Minimal model block; only the fields the runner touches."""
    def __init__(self, weights: Path, model_format):
        self.format = model_format  # use the enum from the imported runner module
        self.weights = weights
        self.extra = {}             # optional


class _CfgOutputs:
    """Where to put runs locally."""
    def __init__(self, root_dir: Path):
        self.root_dir = root_dir


class _CfgPaths:
    """Runner also checks cfg.paths.runs_root as a fallback."""
    def __init__(self, runs_root: Path):
        self.runs_root = runs_root


class _MiniCfg:
    """
    Plain (non-Pydantic) config object.
    We only define attributes that the runner actually reads.
    """
    def __init__(self, tmp_root: Path, model_format):
        # Task/Domain/Benchmark used for paths/labels only
        self.task = type("T", (), {"value": "Classification"})()
        self.domain = type("D", (), {"value": "weeds"})()
        self.benchmark_name = "plantdoc_cls"

        # Dataset attributes the runner may look at (e.g., input_size)
        self.dataset = type("DS", (), {"input_size": 224})()

        self.model = _CfgModel(weights=tmp_root / "dummy.onnx", model_format=model_format)
        self.eval = _CfgEval(batch_size=2)
        self.outputs = _CfgOutputs(root_dir=tmp_root / "runs")
        self.paths = _CfgPaths(runs_root=self.outputs.root_dir)


# ------------------------------------ Test ------------------------------------

@pytest.mark.integration
def test_classifier_metrics_uploaded(monkeypatch, tmp_path: Path, tiny_classification_dataset, dummy_classifier, s3_buckets):
    mod = _import_classifier_runner()

    # Prepare minimal cfg and a dummy weights file (content doesn't matter)
    cfg = _MiniCfg(tmp_path, model_format=mod.ModelFormat.onnx)  # any non-script format is fine
    cfg.model.weights.write_text("fake-onnx-content", encoding="utf-8")

    # Monkeypatch the loader so the runner uses our dummy classifier
    monkeypatch.setattr(mod, "_load_classifier", lambda _cfg: dummy_classifier)
    monkeypatch.setattr(mod, "_load_classifier_with_onnx", lambda _cfg: dummy_classifier) 
    # Ensure ENV for metrics/artifacts upload (buckets provided by s3_buckets fixture)
    os.environ["METRICS_BUCKET"] = s3_buckets["metrics"]
    os.environ["ARTIFACTS_UPLOAD_ENABLED"] = "true"
    os.environ["ARTIFACTS_BUCKET"] = s3_buckets["artifacts"]
    os.environ["ARTIFACTS_PREFIX"] = "agvision"

    # Run the classifier
    runner = mod.ClassifierRunner()
    result = runner.run(tiny_classification_dataset, cfg, cancel_token=None)

    # Local metrics.json must exist
    run_dir = Path(result["artifacts"]["run_dir"])
    metrics_path = run_dir / "metrics.json"
    assert metrics_path.exists(), "metrics.json should be written locally"

    # It must also be uploaded under metrics/{run_id}/metrics.json
    run_id = run_dir.name  # the runner uses the leaf dir as RUN_ID by default
    key = f"metrics/{run_id}/metrics.json"
    keys = list_objects(s3_buckets["metrics"], "metrics/")
    assert key in keys, f"Expected uploaded metrics at s3://{s3_buckets['metrics']}/{key}"

    # Sanity: download and confirm valid JSON with "accuracy"
    dl = tmp_path / "dl_metrics.json"
    download_file(s3_buckets["metrics"], key, dl, skip_if_exists=False)
    data = json.loads(dl.read_text(encoding="utf-8"))
    assert "accuracy" in data
