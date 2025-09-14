# agvision/core/runners/classifier_runner.py
from __future__ import annotations
import json
import time
from pathlib import Path
from typing import Dict, Any, List, Tuple

import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay  # type: ignore

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .base import BaseRunner
from agvision.core.types.runner_result import RunnerResult, ensure_runner_result
from agvision.core.metrics.classification import compute_prf1_accuracy

# חשוב: טעינת רישומי ה-Model Registry בעת עלייה
try:
    import agvision.core.models  # noqa: F401
except Exception:
    pass

from agvision.core.models.registry import load_classifier


# -------------------- Internal “Producers” (פשוט מוציאים if-ים) --------------------

class _ClsPredictionsProducer:
    def produce(self, dataset, config: Dict[str, Any], cancel_token) -> Tuple[List[Dict], List[int], List[int]]:
        raise NotImplementedError

class _ClsFromJsonProducer(_ClsPredictionsProducer):
    def produce(self, dataset, config, cancel_token):
        preds = json.loads(Path(config["predictions_json"]).read_text(encoding="utf-8"))
        y_true = [int(p["label"]) for p in preds]
        y_pred = [int(p["pred"]) for p in preds]
        return preds, y_true, y_pred

class _ClsFromModelProducer(_ClsPredictionsProducer):
    def produce(self, dataset, config, cancel_token):
        model = load_classifier(config)
        bs = int(config.get("batch_size", 16))
        y_true: List[int] = []
        y_pred: List[int] = []
        preds_json: List[Dict[str, Any]] = []
        batch: List[Dict[str, Any]] = []

        it = dataset.iter_samples() if hasattr(dataset, "iter_samples") else iter(dataset)
        for sample in it:
            if _is_cancelled(cancel_token):
                break
            batch.append(sample)
            if len(batch) >= bs:
                _flush(model, batch, y_true, y_pred, preds_json)
                batch.clear()

        if batch and not _is_cancelled(cancel_token):
            _flush(model, batch, y_true, y_pred, preds_json)

        return preds_json, y_true, y_pred

def _build_cls_producer(cfg: Dict[str, Any]) -> _ClsPredictionsProducer:
    return _ClsFromJsonProducer() if cfg.get("predictions_json") else _ClsFromModelProducer()

def _is_cancelled(token) -> bool:
    try: return bool(token.is_set())
    except Exception: return bool(token)

def _flush(model, batch, y_true, y_pred, out_json):
    paths  = [s["path"] for s in batch]
    labels = [int(s["label"]) for s in batch]
    preds, probs = model.predict_batch(paths)  # (List[int], Optional[List[List[float]]])
    y_true.extend(labels); y_pred.extend(preds)
    for s, pred, prob in zip(batch, preds, probs or [[]]*len(batch)):
        out_json.append({
            "id": int(s.get("id", 0)),
            "path": s["path"],
            "label": int(s["label"]),
            "pred": int(pred),
            "probs": prob if prob else None
        })


# -------------------------------- Runner --------------------------------

class ClassifierRunner(BaseRunner):
    """
    - אין if-ים לבחירת מודל/מצב; הכל דרך producers פנימיים ו-Model Registry
    - מייצר predictions.json + confusion_matrix.png
    """

    def run(self, dataset, config: Dict[str, Any], cancel_token) -> RunnerResult:
        start = time.time()
        task = "Classification"
        domain = config.get("domain", "P2")
        bench = config.get("benchmark_id", "bench01")

        out_dir = Path(config.get("out_dir") or self._default_run_dir(task, domain, bench))
        out_dir.mkdir(parents=True, exist_ok=True)
        preds_path = out_dir / "predictions.json"
        cm_path = out_dir / "confusion_matrix.png"

        # הפקת תחזיות (JSON או מודל)
        producer = _build_cls_producer(config)
        preds_json, y_true, y_pred = producer.produce(dataset, config, cancel_token)

        # שמירה + מדדים
        preds_path.write_text(json.dumps(preds_json, ensure_ascii=False), encoding="utf-8")
        class_names = self._class_names(dataset, preds_json)
        metrics = self._metrics(y_true, y_pred, config)
        self._plot_cm(y_true, y_pred, class_names, cm_path)

        result: RunnerResult = {
            "metrics": metrics,
            "artifacts": {
                "predictions_json": str(preds_path),
                "confusion_matrix_png": str(cm_path),
                "runtime_sec": str(round(time.time() - start, 3)),
            },
        }
        return ensure_runner_result(result)

    # -------- helpers (ללא שינוי חיצוני) --------
    @staticmethod
    def _default_run_dir(task: str, domain: str, bench: str) -> str:
        ts = time.strftime("%Y%m%d_%H%M%S")
        return str(Path("runs") / task / domain / bench / ts)

    @staticmethod
    def _metrics(y_true: List[int], y_pred: List[int], config: Dict[str, Any]) -> Dict[str, float]:
        if not y_true:
            return {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
        avg = str(config.get("average", "macro"))
        return compute_prf1_accuracy(y_true, y_pred, average=avg)

    @staticmethod
    def _plot_cm(y_true: List[int], y_pred: List[int], class_names: List[str], out_path: Path) -> None:
        labels = np.arange(len(class_names))
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
        fig, ax = plt.subplots(figsize=(6, 6), dpi=120)
        disp.plot(ax=ax, xticks_rotation=45, colorbar=False)
        fig.tight_layout(); out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path); plt.close(fig)

    @staticmethod
    def _class_names(dataset, preds_json_list: List[Dict[str, Any]]) -> List[str]:
        if hasattr(dataset, "class_names"):
            return dataset.class_names()
        m = 0
        for p in preds_json_list:
            m = max(m, int(p.get("label", 0)), int(p.get("pred", 0)))
        return [str(i) for i in range(m + 1)]
