# agvision/core/runners/classifier_runner.py
from __future__ import annotations
from pathlib import Path
from typing import Dict, Any, List
import json
import time

import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay  # type: ignore

import matplotlib
matplotlib.use("Agg")  # headless backend for test/CI
import matplotlib.pyplot as plt

from .base import BaseRunner
from agvision.core.types.runner_result import ensure_runner_result
from agvision.core.metrics.classification import compute_prf1_accuracy
from agvision.core.eval.reporter import make_run_dir

# Optional: load from the Model Registry if no model instance is provided
try:
    from agvision.core.models.registry import load_classifier as _load_from_registry
except Exception:
    _load_from_registry = None


def _load_classifier(config: Dict[str, Any]):
    """
    Prefer a model instance given in config['model'], otherwise try the registry.
    The model is expected to expose either:
      - predict_batch(paths) -> (List[int], Optional[List[List[float]]])
      - predict(path) -> int
    """
    m = config.get("model")
    if m and (hasattr(m, "predict_batch") or hasattr(m, "predict")):
        return m
    if _load_from_registry:
        return _load_from_registry(config)
    raise RuntimeError("Classifier model not provided and registry is unavailable.")


def _iter_samples(dataset):
    """Yield dataset samples. Adapters may implement iter_samples(); fallback to iter(dataset)."""
    return dataset.iter_samples() if hasattr(dataset, "iter_samples") else iter(dataset)


def _flush_batch(model, batch: List[Dict[str, Any]], y_true, y_pred, out_preds):
    """
    Run a batch through the model and append:
      - numeric labels/preds to y_true/y_pred
      - a JSONL-style record to out_preds for artifact saving
    Each item in batch must contain: {'path': str, 'label': int, 'id'?: int}
    """
    paths = [s["path"] for s in batch]
    labels = [int(s["label"]) for s in batch]
    if hasattr(model, "predict_batch"):
        preds, probs = model.predict_batch(paths)  # preds: List[int], probs: Optional[List[List[float]]]
    else:
        preds = [int(model.predict(p)) for p in paths]
        probs = None

    y_true.extend(labels)
    y_pred.extend([int(p) for p in preds])

    # Persist per-sample details (probs can be None)
    for s, pred, prob in zip(batch, preds, (probs or [[]] * len(batch))):
        out_preds.append({
            "id": int(s.get("id", 0)),
            "path": s["path"],
            "label": int(s["label"]),
            "pred": int(pred),
            "probs": (prob if prob else None),
        })


def _class_names(dataset, preds_json_list: List[Dict[str, Any]]) -> List[str]:
    """
    Resolve class names from the dataset if available; otherwise synthesize
    a numeric label list [0..max(label,pred)] based on the predictions file.
    """
    if hasattr(dataset, "class_names"):
        return dataset.class_names()
    m = 0
    for p in preds_json_list:
        m = max(m, int(p.get("label", 0)), int(p.get("pred", 0)))
    return [str(i) for i in range(m + 1)]


def _plot_cm(y_true: List[int], y_pred: List[int], class_names: List[str], out_path: Path) -> None:
    """Save a confusion-matrix image; skip plotting for empty inputs."""
    if not y_true:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        return
    labels = np.arange(len(class_names))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(6, 6), dpi=120)
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(ax=ax, xticks_rotation=45, colorbar=False)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


class ClassifierRunner(BaseRunner):
    """
    Minimal classifier runner:
      - If config['predictions_json'] is provided: load predictions from disk.
      - Else: load a model (config['model'] or registry) and infer in batches.
      - Always returns {'metrics': numeric-only, 'artifacts': paths}.
    """

    def run(self, dataset, config: Dict[str, Any], cancel_token=None):
        task   = "Classification"
        domain = str(config.get("domain", "P1"))
        bench  = str(config.get("benchmark_id", "bench01"))
        out_dir = Path(config.get("out_dir") or make_run_dir(task, domain, bench))
        out_dir.mkdir(parents=True, exist_ok=True)

        preds_path = out_dir / "predictions.json"
        cm_path    = out_dir / "confusion_matrix.png"

        # 1) Predictions
        if config.get("predictions_json"):
            preds = json.loads(Path(config["predictions_json"]).read_text(encoding="utf-8"))
            y_true = [int(p["label"]) for p in preds]
            y_pred = [int(p["pred"]) for p in preds]
        else:
            model = _load_classifier(config)
            bs = int(config.get("batch_size", 16))
            it = _iter_samples(dataset)
            batch, preds, y_true, y_pred = [], [], [], []
            for sample in it:
                if cancel_token and getattr(cancel_token, "is_set", lambda: False)():
                    break
                batch.append(sample)
                if len(batch) >= bs:
                    _flush_batch(model, batch, y_true, y_pred, preds)
                    batch.clear()
            if batch and not (cancel_token and getattr(cancel_token, "is_set", lambda: False)()):
                _flush_batch(model, batch, y_true, y_pred, preds)

        # 2) Artifacts + metrics (numeric-only)
        preds_path.write_text(json.dumps(preds, ensure_ascii=False), encoding="utf-8")
        class_names = _class_names(dataset, preds)
        metrics = (compute_prf1_accuracy(y_true, y_pred, average=str(config.get("average", "macro")))
                   if y_true else {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0})

        _plot_cm(y_true, y_pred, class_names, cm_path)

        return ensure_runner_result({
            "metrics": metrics,
            "artifacts": {
                "predictions_json": str(preds_path),
                "confusion_matrix_png": str(cm_path),
            },
        })
