# agvision/core/runners/detector_runner.py
from __future__ import annotations
from typing import Dict, Any, List
from pathlib import Path
import json

from .base import Runner
from ..types.runner_result import RunnerResult
from ..metrics.detection import evaluate_coco
from ..eval.reporter import make_run_dir, save_predictions, save_summary

# טעינת רישומי מודלים (אם קיימים)
try:
    import agvision.core.models  # noqa: F401
except Exception:
    pass
from agvision.core.models.registry import load_detector


def _image_ids_from(dataset) -> List[int]:
    if hasattr(dataset, "image_ids"):
        ids = dataset.image_ids()
        return list(ids) if not isinstance(ids, list) else ids
    if hasattr(dataset, "iter_images"):
        return [int(s["id"]) for s in dataset.iter_images()]
    if hasattr(dataset, "coco_gt"):
        try:
            return list(dataset.coco_gt().getImgIds())
        except Exception:
            pass
    return []

def _is_cancelled(token) -> bool:
    try:
        return bool(token.is_set())
    except Exception:
        return bool(token)

class DetectorRunner(Runner):
    """Minimal detector runner: eval-only (JSON) OR inference via registry model."""

    def run(self, dataset, config: Dict[str, Any], cancel_token) -> RunnerResult:
        task   = "Detection"
        domain = str(config.get("domain", "P1"))
        bench  = str(config.get("benchmark_id", "bench01"))

        out_dir = config.get("out_dir")
        run_dir = Path(out_dir) if out_dir else make_run_dir(task, domain, bench)
        run_dir.mkdir(parents=True, exist_ok=True)

        # --- 1) predictions source: either JSON path (eval-only) or inference ---
        preds_path: str
        image_ids: List[int] = _image_ids_from(dataset)

        if config.get("predictions_json"):  # eval-only: לא מעתיקים, בדיוק מה שהטסט מצפה
            preds_path = str(config["predictions_json"])
        else:
            # Inference דרך Model Registry
            model = load_detector(config)
            bs = int(config.get("batch_size", 1))
            preds_coco: List[Dict[str, Any]] = []

            batch, metas = [], []
            it = dataset.iter_images() if hasattr(dataset, "iter_images") else iter(dataset)
            for sample in it:
                if _is_cancelled(cancel_token):
                    break
                sid = int(sample["id"])
                batch.append(sample)
                metas.append({"id": sid})
                if len(batch) >= bs:
                    for dets, meta in zip(model.predict_batch(batch), metas):
                        for (x1, y1, x2, y2, score, cls_id) in dets:
                            preds_coco.append({
                                "image_id": int(meta["id"]),
                                "category_id": int(cls_id),
                                "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                                "score": float(score),
                            })
                    batch, metas = [], []
            if batch and not _is_cancelled(cancel_token):
                for dets, meta in zip(model.predict_batch(batch), metas):
                    for (x1, y1, x2, y2, score, cls_id) in dets:
                        preds_coco.append({
                            "image_id": int(meta["id"]),
                            "category_id": int(cls_id),
                            "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                            "score": float(score),
                        })

            preds_path = save_predictions(run_dir, preds_coco)

        # --- 2) evaluate + persist summary ---
        metrics = evaluate_coco(dataset.coco_gt(), preds_path, image_ids)
        save_summary(run_dir, metrics, config)

        return RunnerResult(
            metrics=metrics,
            artifacts={"predictions_json": preds_path, "run_dir": str(run_dir)},
        )