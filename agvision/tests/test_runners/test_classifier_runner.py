"""
Integration tests for the Classification pipeline (no app code changes required).

Covers:
  - Eval-only path: compute metrics from an existing predictions.json
  - Inference via script model: predict_batch(...)->(preds, probs) and label-only path
  - Inference via registry path (onnx) by monkeypatching the runner's load_classifier
  - Cooperative cancellation
  - Artifacts contract: predictions.json path, run_dir, runtime_sec presence
"""

from __future__ import annotations
import json
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any, Dict, List

import pytest

from agvision.core.runners.classifier_runner import ClassifierRunner
from agvision.core.config.schema import ModelFormat
from agvision.core.datasets.classification_folder import ClassificationFolderAdapter
from agvision.core.background.cancel_token import CancelToken


# ------------------------------ helpers ------------------------------

def _make_fake_image(p: Path) -> None:
    """Create a tiny placeholder image file. The adapter only checks extensions."""
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"\x00")


def _build_tiny_dataset(tmp: Path, layout: str = "val_only", classes=("A", "B"), n_per_class=3) -> Path:
    """
    Build a minimal on-disk classification dataset structure.

    layout:
      - "val_only": <root>/<Class>/*.jpg     (treated as single 'val' split)
      - "split":    <root>/{train,val}/<Class>/*.jpg

    Returns:
      dataset root path.
    """
    root = tmp / "data"
    root.mkdir(parents=True, exist_ok=True)

    if layout == "split":
        for split in ("train", "val"):
            for c in classes:
                for i in range(n_per_class):
                    _make_fake_image(root / split / c / f"im_{c}_{i}.jpg")
    else:
        for c in classes:
            for i in range(n_per_class):
                _make_fake_image(root / c / f"im_{c}_{i}.jpg")

    return root


def _adapter_from_root(root: Path) -> ClassificationFolderAdapter:
    """Build the adapter using its from_config(...) factory, with a minimal fake cfg object."""
    cfg = NS(dataset=NS(root=str(root), train_dir=None, val_dir=None, test_dir=None, extensions=[".jpg"]))
    return ClassificationFolderAdapter.from_config(cfg)


def _mk_cfg_eval_only(runs_root: Path, domain="plant_disease", bench_id="benchX",
                      metrics: List[str] | None = None, preds_json: Path | None = None) -> Any:
    """
    Minimal config object for Eval-only path. Runner uses attributes dynamically.
    """
    metrics = metrics or ["accuracy", "precision", "recall", "f1"]
    return NS(
        model=NS(format=ModelFormat.script, name="dummy", path="", extra={}),  # unused in eval-only
        eval=NS(device="cpu", batch_size=4, metrics=metrics,
                params={"predictions_json": str(preds_json) if preds_json else None,
                        "metrics_strict": True, "average": "macro"}),
        domain=domain,
        benchmark_id=bench_id,
        paths=NS(runs_root=runs_root),
        dataset=NS(input_size=224),  # harmless for eval-only
    )


def _mk_cfg_infer_script(runs_root: Path, script_path: Path, domain="plant_disease", bench_id="benchX",
                         metrics: List[str] | None = None, average: str = "macro") -> Any:
    """
    Minimal config for inference via script model.
    """
    metrics = metrics or ["accuracy", "precision", "recall", "f1"]
    return NS(
        model=NS(format=ModelFormat.script, name="test_model", path="",
                 extra={"script_path": str(script_path), "entrypoint": "build"}),
        eval=NS(device="cpu", batch_size=4, metrics=metrics,
                params={"metrics_strict": True, "average": average}),
        domain=domain,
        benchmark_id=bench_id,
        paths=NS(runs_root=runs_root),
        dataset=NS(input_size=224),
    )


def _write_script_model(script_file: Path, num_classes: int = 2, with_probs: bool = True) -> None:
    """
    Write a tiny classifier script compatible with ClassifierRunner:
      - exposes build(cfg) -> model
      - model.predict_batch(paths) -> (preds, probs?)   (probs optional)
    """
    script_file.parent.mkdir(parents=True, exist_ok=True)
    code = f'''
def build(cfg):
    class _M:
        def __init__(self, k: int, with_probs: bool):
            self.k = int(k)
            self.with_probs = bool(with_probs)

        def predict_batch(self, paths):
            # Deterministic pattern: alternating labels 0..k-1
            preds = [i % self.k for i, _p in enumerate(paths)]
            if not self.with_probs:
                return preds
            # Valid probability vectors (one-hot-ish on predicted class)
            probs = []
            for p in preds:
                v = [0.0] * self.k
                v[p] = 1.0
                probs.append(v)
            return preds, probs
    return _M({num_classes}, {with_probs})
'''
    script_file.write_text(code, encoding="utf-8")


def _collect_samples(adapter: ClassificationFolderAdapter):
    return list(adapter.iter_samples("val"))


# ------------------------------ tests ------------------------------

def test_eval_only_path_computes_requested_metrics(tmp_path: Path):
    """
    Given a predictions.json produced elsewhere, the runner should:
      - skip inference
      - compute exactly the requested metrics
      - return artifacts pointing to the same predictions_json and a run_dir
    """
    root = _build_tiny_dataset(tmp_path, layout="val_only", classes=("A", "B"), n_per_class=3)
    adapter = _adapter_from_root(root)
    samples = _collect_samples(adapter)

    # Perfect predictions with probs
    preds = []
    for s in samples:
        lbl = int(s["label"])
        C = adapter.num_classes()
        probs = [0.0] * C
        probs[lbl] = 1.0
        preds.append({"id": int(s["id"]), "path": s["path"], "label": lbl, "pred": lbl, "probs": probs})

    run_root = tmp_path / "runs"
    preds_json = tmp_path / "predictions.json"
    preds_json.write_text(json.dumps(preds, ensure_ascii=False), encoding="utf-8")

    cfg = _mk_cfg_eval_only(run_root, metrics=["accuracy", "precision", "recall", "f1"], preds_json=preds_json)
    res = ClassifierRunner().run(adapter, cfg, cancel_token=None)

    # Metrics contract
    m = res["metrics"]
    for k in ("accuracy", "precision", "recall", "f1"):
        assert k in m
        assert 0.99 <= m[k] <= 1.0  # perfect

    # Artifacts contract
    a = res["artifacts"]
    assert a["predictions_json"] == str(preds_json)
    assert "run_dir" in a and Path(a["run_dir"]).exists()
    assert "runtime_sec" in a and float(a["runtime_sec"]) >= 0.0


def test_inference_path_with_script_model_and_topk(tmp_path: Path):
    """
    Build a script model that returns (preds, probs) and request top-k metrics.
    The runner must:
      - write predictions.json
      - compute top1/top2 when probs exist
    """
    root = _build_tiny_dataset(tmp_path, layout="split", classes=("A", "B"), n_per_class=2)
    adapter = _adapter_from_root(root)

    script_file = tmp_path / "models" / "demo_model.py"
    _write_script_model(script_file, num_classes=2, with_probs=True)

    run_root = tmp_path / "runs"
    cfg = _mk_cfg_infer_script(run_root, script_file, metrics=["accuracy", "top1", "top2", "precision", "recall"])

    res = ClassifierRunner().run(adapter, cfg, cancel_token=None)

    # Artifacts exist
    a = res["artifacts"]
    preds_path = Path(a["predictions_json"])
    assert preds_path.exists() and preds_path.is_file()

    # Check predictions schema (id/path/label/pred/probs)
    rows = json.loads(preds_path.read_text(encoding="utf-8"))
    assert isinstance(rows, list) and len(rows) > 0
    for r in rows:
        assert {"id", "path", "label", "pred"}.issubset(set(r.keys()))
        assert isinstance(r.get("probs"), list)

    # Metrics include requested keys; top2 should be 1.0 with 2 classes
    m = res["metrics"]
    for k in ("accuracy", "top1", "top2", "precision", "recall"):
        assert k in m
    assert 0.0 <= m["top1"] <= 1.0
    assert abs(m["top2"] - 1.0) < 1e-9


def test_inference_path_without_probs_still_computes_label_only_metrics(tmp_path: Path):
    """
    When the model does NOT return probabilities, label-only metrics must still work.
    We deliberately avoid requesting any top-k/AUROC metrics here.
    """
    root = _build_tiny_dataset(tmp_path, layout="val_only", classes=("A", "B"), n_per_class=4)
    adapter = _adapter_from_root(root)

    script_file = tmp_path / "models" / "demo_model_no_probs.py"
    _write_script_model(script_file, num_classes=2, with_probs=False)

    run_root = tmp_path / "runs"
    cfg = _mk_cfg_infer_script(run_root, script_file, metrics=["accuracy", "precision", "recall", "f1"])

    res = ClassifierRunner().run(adapter, cfg, cancel_token=None)

    m = res["metrics"]
    for k in ("accuracy", "precision", "recall", "f1"):
        assert k in m


def test_inference_batches_and_writes_predictions_with_probs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """
    Inference via registry path (onnx): patch the symbol inside the runner module so it receives a DummyModel.
    """
    # Dataset of 5 samples
    paths = []
    for i in range(5):
        p = tmp_path / f"im_{i}.jpg"
        p.write_bytes(b"\x00")
        paths.append(str(p))
    samples = [{"id": i + 1, "path": p, "label": (i % 3)} for i, p in enumerate(paths)]

    class _DS:
        def iter_samples(self):
            for s in samples:
                yield s

    # Start from script cfg then force registry code path
    cfg = _mk_cfg_infer_script(
        runs_root=tmp_path / "runs",
        script_path=tmp_path / "dummy_will_be_ignored.py",
        metrics=["accuracy", "top2"],
    )
    cfg.model.format = ModelFormat.onnx
    cfg.dataset = NS(input_size=224)
    cfg.model.path = str(tmp_path / "fake.onnx")  # recognizable extension

    class DummyModel:
        def predict_batch(self, batch_paths: List[str]):
            preds = [(i % 3) for i, _ in enumerate(batch_paths)]
            probs = []
            for pr in preds:
                v = [0.1, 0.1, 0.1]
                v[pr] = 0.8
                probs.append(v)
            return preds, probs

    # Patch the *runner's* symbol (not the registry module)
    import agvision.core.runners.classifier_runner as cr
    monkeypatch.setattr(cr, "load_classifier", lambda opts: DummyModel(), raising=True)

    res = ClassifierRunner().run(_DS(), cfg, cancel_token=None)

    # artifacts
    pred_path = Path(res["artifacts"]["predictions_json"])
    assert pred_path.exists(), "predictions.json must be written on inference path"
    rows = json.loads(pred_path.read_text(encoding="utf-8"))
    assert len(rows) == len(samples)
    assert all(isinstance(r.get("probs"), list) for r in rows)
    assert "accuracy" in res["metrics"] and "top2" in res["metrics"]


def test_cancellation_stops_early(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """
    The runner should cooperate with CancelToken; once set, processing stops early.
    """
    # 20 samples
    paths = []
    for i in range(20):
        p = tmp_path / f"im_{i}.jpg"
        p.write_bytes(b"\x00")
        paths.append(str(p))
    samples = [{"id": i + 1, "path": p, "label": (i % 2)} for i, p in enumerate(paths)]

    class _DS:
        def iter_samples(self):
            for s in samples:
                yield s

    cfg = _mk_cfg_infer_script(
        runs_root=tmp_path / "runs",
        script_path=tmp_path / "ignored.py",
        metrics=["accuracy"],
    )
    cfg.model.format = ModelFormat.onnx
    cfg.dataset = NS(input_size=224)
    cfg.model.path = str(tmp_path / "fake.onnx")

    class DummyModel:
        def predict_batch(self, batch_paths: List[str]):
            preds = [0 for _ in batch_paths]
            probs = [[0.9, 0.1] for _ in batch_paths]
            return preds, probs

    import core.runners.classifier_runner as cr
    monkeypatch.setattr(cr, "load_classifier", lambda opts: DummyModel(), raising=True)

    tok = CancelToken()

    # Trigger cancellation after the second batch call
    orig_predict = DummyModel.predict_batch
    calls = {"n": 0}

    def wrapped(self, batch_paths: List[str]):
        calls["n"] += 1
        if calls["n"] == 2:
            tok.set()
        return orig_predict(self, batch_paths)

    monkeypatch.setattr(DummyModel, "predict_batch", wrapped, raising=True)

    res = ClassifierRunner().run(_DS(), cfg, cancel_token=tok)
    data = json.loads(Path(res["artifacts"]["predictions_json"]).read_text(encoding="utf-8"))
    assert 0 < len(data) < len(samples), "cancellation should stop before consuming all samples"
