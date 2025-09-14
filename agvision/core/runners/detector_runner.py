# agvision/core/runners/detector_runner.py
from __future__ import annotations
from typing import Dict, Any, List, Tuple
from pathlib import Path
import json

from .base import Runner
from ..types.runner_result import RunnerResult
from ..metrics.detection import evaluate_coco
from ..eval.reporter import make_run_dir, save_predictions, save_summary

# טעינת רישומי מודלים
try:
    import agvision.core.models  # noqa: F401
except Exception:
    pass

from agvision.core.models.registry import load_detector


# -------------------- Internal “Producers” --------------------

class _DetPredictionsProducer:
    def produce(self, dataset, config: Dict[str, Any], cancel_token) -> Tuple[List[Dict[str, Any]], List[int]]:
        raise NotImplementedError

class _DetFromJsonProducer(_DetPredictionsProducer):
    def produce(self, dataset, config, cancel_token):
        preds = json.loads(Path(config["predictions_json"]).read_text(encoding="utf-8"))
        image_ids = _image_ids_from(dataset)
        return preds, image_ids

class _DetFromModelProducer(_DetPredictionsProducer):
    def __init__(self, model): self.model = model
    def produce(self, dataset, config, cancel_token):
        bs = int(config.get("batch_size", 1))
        preds_coco: List[Dict[str, Any]] = []
        batch, metas, image_ids = [], [], []

        it = dataset.iter_images() if hasattr(dataset, "iter_images") else iter(dataset)
        for sample in it:
            if _is_cancelled(cancel_token):
                break
            sid = int(sample["id"])
            image_ids.append(sid)
            batch.append(sample); metas.append({"id": sid})
            if len(batch) >= bs:
                _infer_merge(self.model, batch, metas, preds_coco)
                batch, metas = [], []

        if batch and not _is_cancelled(cancel_token):
            _infer_merge(self.model, batch, metas, preds_coco)

        return preds_coco, image_ids

def _build_det_producer(cfg: Dict[str, Any]) -> _DetPredictionsProducer:
    if cfg.get("predictions_json"):
        return _DetFromJsonProducer()
    return _DetFromModelProducer(load_detector(cfg))

def _is_cancelled(token) -> bool:
    try: return bool(token.is_set())
    except Exception: return bool(token)

def _infer_merge(model, batch, metas, out_preds):
    dets_per_img = model.predict_batch(batch)  # [[(x1,y1,x2,y2,score,cls_id),...], ...]
    for dets, meta in zip(dets_per_img, metas):
        for (x1, y1, x2, y2, score, cls_id) in dets:
            out_preds.append({
                "image_id": int(meta["id"]),
                "category_id": int(cls_id),
                "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                "score": float(score),
            })

def _image_ids_from(dataset) -> List[int]:
    if hasattr(dataset, "image_ids"):
        ids = dataset.image_ids()
        return list(ids) if not isinstance(ids, list) else ids
    if hasattr(dataset, "iter_images"):
        return [int(s["id"]) for s in dataset.iter_images()]
    if hasattr(dataset, "coco_gt"):
        try: return list(dataset.coco_gt().getImgIds())
        except Exception: pass
    return []


# -------------------------------- Runner --------------------------------

class DetectorRunner(Runner):
    """Runner for object detection evaluation (no ifs inside)."""

    def run(self, dataset, config: Dict[str, Any], cancel_token) -> RunnerResult:
        task   = "Detection"
        domain = str(config.get("domain", "P1"))
        bench  = str(config.get("benchmark_id", "bench01"))

        # run dir
        out_dir = config.get("out_dir")
        run_dir = Path(out_dir) if out_dir else make_run_dir(task, domain, bench)
        run_dir.mkdir(parents=True, exist_ok=True)

        # תחזיות (JSON או מודל דרך Model Registry)
        producer = _build_det_producer(config)
        preds_coco, image_ids = producer.produce(dataset, config, cancel_token)

        # שמירה + הערכה
        preds_path = save_predictions(run_dir, preds_coco)
        metrics = evaluate_coco(dataset.coco_gt(), preds_path, image_ids)
        save_summary(run_dir, metrics, config)

        return RunnerResult(
            metrics=metrics,
            artifacts={"predictions_json": preds_path, "run_dir": str(run_dir)},
        )
