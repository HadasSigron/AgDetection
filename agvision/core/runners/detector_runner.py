from __future__ import annotations
from typing import Dict, Any, Tuple, List
from pathlib import Path

from .base import Runner
from core.models.simulate import SimulatedDetector
from core.models.yolo import YoloDetector
from core.metrics.detection import evaluate_coco
from core.eval.reporter import make_run_dir, save_predictions, save_summary

class DetectorRunner(Runner):
    """Runner for object detection evaluation."""

    def run(self, dataset, config: Dict[str, Any], cancel_token) -> Tuple[Dict, Dict]:
        task   = "Detection"
        domain = str(config.get("domain", "P1"))
        bench  = str(config.get("benchmark_id", "bench01"))

        # prepare run dir (if not provided)
        out_dir = config.get("out_dir")
        if out_dir:
            run_dir = Path(out_dir)
            run_dir.mkdir(parents=True, exist_ok=True)
        else:
            run_dir = make_run_dir(task, domain, bench)

        # Eval-only: compute metrics for ready-made predictions.json (no inference)
        if config.get("predictions_json"):
            preds_path = Path(config["predictions_json"])
            metrics = evaluate_coco(dataset.coco_gt(), str(preds_path), getattr(dataset, "image_ids", lambda: [])())
            save_summary(run_dir, metrics, config)
            return metrics, {"predictions_json": str(preds_path), "run_dir": str(run_dir)}

        # choose model wrapper
        model = None
        if config.get("simulate"):
            model = SimulatedDetector()
        else:
            mp = str(config.get("model_path", "")).strip()
            if mp.lower().endswith(".pt"):
                model = YoloDetector(
                    mp,
                    conf=float(config.get("conf_threshold", 0.25)),
                    iou=float(config.get("iou_threshold", 0.45)),
                    imgsz=int(config.get("imgsz", 640)),
                    device=config.get("device"),   # "cuda"/"cpu"/None
                    half=bool(config.get("half", False)),
                )
            else:
                raise RuntimeError("Unsupported model format. Use .pt or set simulate=True or predictions_json.")

        # inference loop (batched)
        preds_coco: List[Dict[str, Any]] = []
        batch, metas = [], []
        bs = int(config.get("batch_size", 1))
        image_ids = []

        for sample in dataset.iter_images():
            if _is_cancelled(cancel_token):
                break
            image_ids.append(int(sample["id"]))
            batch.append(sample); metas.append({"id": int(sample["id"])})
            if len(batch) >= bs:
                _infer_merge(model, batch, metas, preds_coco)
                batch, metas = [], []

        if batch:
            _infer_merge(model, batch, metas, preds_coco)

        # save predictions and evaluate
        preds_path = save_predictions(run_dir, preds_coco)
        metrics = evaluate_coco(dataset.coco_gt(), preds_path, image_ids)
        save_summary(run_dir, metrics, config)

        artifacts = {
            "predictions_json": preds_path,
            "run_dir": str(run_dir),
        }
        return metrics, artifacts

def _is_cancelled(cancel_token) -> bool:
    try:
        return bool(cancel_token.is_set())
    except Exception:
        return False

def _infer_merge(model, batch: List[Dict[str, Any]], metas: List[Dict[str, Any]], out_preds: List[Dict[str, Any]]):
    dets_per_img = model.predict_batch(batch)
    for dets, meta in zip(dets_per_img, metas):
        for (x1, y1, x2, y2, score, cls_id) in dets:
            w = float(x2 - x1)
            h = float(y2 - y1)
            out_preds.append({
                "image_id": int(meta["id"]),
                "category_id": int(cls_id),
                "bbox": [float(x1), float(y1), w, h],
                "score": float(score),
            })
