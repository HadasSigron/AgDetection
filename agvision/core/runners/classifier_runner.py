# core/runners/classifier_runner.py
from __future__ import annotations
import json
import time
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay  # type: ignore

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .base import BaseRunner
from agvision.core.types.runner_result import RunnerResult, ensure_runner_result
from agvision.core.models.torchscript import TorchscriptClassifier, SimulatedClassifier
from agvision.core.metrics.classification import compute_prf1_accuracy


class ClassifierRunner(BaseRunner):
    """
    Classification Runner that conforms to BaseRunner Protocol.
    - Iterates dataset -> runs inference -> collects y_true/y_pred
    - Computes accuracy / precision / recall / F1 (via core.metrics.classification)
    - Produces artifacts: predictions.json + confusion_matrix.png
    - Supports cancel via cancel_token.is_set()
    """

    def run(self, dataset, config: Dict[str, Any], cancel_token) -> RunnerResult:
        """
        Execute classification evaluation on a normalized dataset adapter.

        Args:
            dataset: Must expose:
                     - iter_samples() -> iterable of dicts with keys {id, path, label}
                     - class_names() -> List[str] (optional but preferred)
                     - num_classes() -> int (optional)
            config:  Keys:
                     - domain, benchmark_id, out_dir (optional)
                     - simulate (bool) OR model_path (TorchScript .pt/.ts)
                     - batch_size (int), imgsz (int), device ("cpu"/"cuda")
                     - average: "macro" | "micro" | "weighted" (default "macro")
                     - predictions_json (eval-only)
            cancel_token: object with is_set() -> bool, or simple boolean.

        Returns:
            RunnerResult: {"metrics": {...}, "artifacts": {...}}
        """
        start = time.time()
        task = "Classification"
        domain = config.get("domain", "P2")
        bench = config.get("benchmark_id", "bench01")

        out_dir = Path(config.get("out_dir") or self._default_run_dir(task, domain, bench))
        out_dir.mkdir(parents=True, exist_ok=True)
        preds_path = out_dir / "predictions.json"
        cm_path = out_dir / "confusion_matrix.png"

        # ---------- Eval-only (skip inference) ----------
        if config.get("predictions_json"):
            preds = json.loads(Path(config["predictions_json"]).read_text(encoding="utf-8"))
            y_true = [int(p["label"]) for p in preds]
            y_pred = [int(p["pred"]) for p in preds]
            class_names = self._get_class_names(dataset, preds)
            metrics = self._compute_metrics(y_true, y_pred, config)
            self._plot_cm(y_true, y_pred, class_names, cm_path)

            result: RunnerResult = {
                "metrics": metrics,
                "artifacts": {
                    "predictions_json": str(config["predictions_json"]),
                    "confusion_matrix_png": str(cm_path),
                    "runtime_sec": str(round(time.time() - start, 3)),
                },
            }
            return ensure_runner_result(result)

        # ---------- Load model wrapper ----------
        n_classes = self._num_classes(dataset)
        if config.get("simulate", False):
            model = SimulatedClassifier(n_classes=n_classes)
            model_kind = "simulate"
        else:
            mp = str(config.get("model_path", "")).strip()
            if not mp:
                raise ValueError("model_path is required unless simulate=True or predictions_json is provided.")
            device = str(config.get("device", "cpu"))
            imgsz = int(config.get("imgsz", 224))
            model = TorchscriptClassifier(mp, device=device, imgsz=imgsz)
            model_kind = "torchscript"

        # ---------- Iterate dataset + inference ----------
        batch_size = int(config.get("batch_size", 16))
        y_true: List[int] = []
        y_pred: List[int] = []
        all_preds_json: List[Dict[str, Any]] = []

        batch: List[Dict[str, Any]] = []
        for sample in dataset.iter_samples():
            if self._is_cancelled(cancel_token):
                break
            batch.append(sample)
            if len(batch) >= batch_size:
                self._flush_batch(model, batch, y_true, y_pred, all_preds_json)
                batch.clear()

        if batch and not self._is_cancelled(cancel_token):
            self._flush_batch(model, batch, y_true, y_pred, all_preds_json)

        # ---------- Save predictions ----------
        preds_path.write_text(json.dumps(all_preds_json, ensure_ascii=False), encoding="utf-8")

        # ---------- Metrics + Confusion Matrix ----------
        class_names = getattr(dataset, "class_names", lambda: [str(i) for i in range(n_classes)])()
        metrics = self._compute_metrics(y_true, y_pred, config)
        self._plot_cm(y_true, y_pred, class_names, cm_path)

        result: RunnerResult = {
            "metrics": metrics,
            "artifacts": {
                "predictions_json": str(preds_path),
                "confusion_matrix_png": str(cm_path),
                "model_kind": model_kind,
                "runtime_sec": str(round(time.time() - start, 3)),
            },
        }
        return ensure_runner_result(result)

    # ----------------- helpers -----------------
    @staticmethod
    def _default_run_dir(task: str, domain: str, bench: str) -> str:
        ts = time.strftime("%Y%m%d_%H%M%S")
        return str(Path("runs") / task / domain / bench / ts)

    @staticmethod
    def _is_cancelled(cancel_token) -> bool:
        try:
            return bool(cancel_token.is_set())
        except Exception:
            return bool(cancel_token)

    @staticmethod
    def _num_classes(dataset) -> int:
        if hasattr(dataset, "num_classes"):
            return int(dataset.num_classes())
        if hasattr(dataset, "class_names"):
            return len(dataset.class_names())
        return 1000  # fallback

    @staticmethod
    def _compute_metrics(y_true: List[int], y_pred: List[int], config: Dict[str, Any]) -> Dict[str, float]:
        """
        Compute metrics via core.metrics.classification.
        Respects config["average"] if provided (macro/micro/weighted).
        """
        if not y_true:
            return {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
        avg = str(config.get("average", "macro"))
        return compute_prf1_accuracy(y_true, y_pred, average=avg)

    @staticmethod
    def _plot_cm(y_true: List[int], y_pred: List[int], class_names: List[str], out_path: Path) -> None:
        """
        Save a confusion matrix plot to out_path using sklearn's ConfusionMatrixDisplay.
        """
        labels = np.arange(len(class_names))
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
        fig, ax = plt.subplots(figsize=(6, 6), dpi=120)
        disp.plot(ax=ax, xticks_rotation=45, colorbar=False)
        fig.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path)
        plt.close(fig)

    @staticmethod
    def _get_class_names(dataset, preds_json_list: List[Dict[str, Any]]) -> List[str]:
        """
        Try dataset.class_names(); fallback to deriving class count from predictions.
        """
        if hasattr(dataset, "class_names"):
            return dataset.class_names()
        max_c = 0
        for p in preds_json_list:
            max_c = max(max_c, int(p.get("label", 0)), int(p.get("pred", 0)))
        return [str(i) for i in range(max_c + 1)]

    @staticmethod
    def _flush_batch(model, batch: List[Dict[str, Any]], y_true, y_pred, out_json):
        """
        Run inference on a batch and append to collectors.
        Expects: model.predict_batch(paths) -> (preds: List[int], probs: Optional[List[List[float]]]).
        """
        paths = [s["path"] for s in batch]
        labels = [int(s["label"]) for s in batch]
        preds, probs = model.predict_batch(paths)
        y_true.extend(labels)
        y_pred.extend(preds)
        for s, pred, prob in zip(batch, preds, probs or [[]] * len(batch)):
            out_json.append({
                "id": int(s.get("id", 0)),
                "path": s["path"],
                "label": int(s["label"]),
                "pred": int(pred),
                "probs": prob if prob else None
            })
