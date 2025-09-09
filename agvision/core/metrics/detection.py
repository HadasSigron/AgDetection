from __future__ import annotations
from typing import Dict, List
import json
import os

def _zero_metrics() -> Dict[str, float]:
    return {
        "mAP@0.5:0.95": 0.0,
        "AP@0.5": 0.0,
        "AP@0.75": 0.0,
        "AR_all": 0.0,
    }

def evaluate_coco(coco_gt, predictions_json: str, img_ids: List[int] | None = None) -> Dict[str, float]:
    """
    Evaluate COCO metrics (bbox). Robust to:
    - missing 'info'/'licenses' in GT
    - empty predictions (skip loadRes; return zero metrics)
    """
    # If predictions file is missing or empty list, return zeros.
    if not os.path.exists(predictions_json):
        return _zero_metrics()
    try:
        with open(predictions_json, "r", encoding="utf-8") as f:
            preds = json.load(f)
    except Exception:
        # If malformed, be conservative and return zero metrics
        return _zero_metrics()
    if not isinstance(preds, list):
        return _zero_metrics()
    if len(preds) == 0:
        return _zero_metrics()

    # Ensure minimal required COCO keys exist in GT dataset
    ds = coco_gt.dataset
    if "info" not in ds:
        ds["info"] = {"description": "auto-filled by evaluate_coco"}
    if "licenses" not in ds:
        ds["licenses"] = []
    for im in ds.get("images", []):
        if "license" not in im:
            im["license"] = 0

    from pycocotools.cocoeval import COCOeval
    coco_dt = coco_gt.loadRes(preds)  # pass parsed list instead of path
    ev = COCOeval(coco_gt, coco_dt, iouType="bbox")
    if img_ids:
        ev.params.imgIds = list(set(img_ids))
    ev.evaluate(); ev.accumulate(); ev.summarize()
    s = ev.stats
    return {
        "mAP@0.5:0.95": float(s[0]),
        "AP@0.5": float(s[1]),
        "AP@0.75": float(s[2]),
        "AR_all": float(s[8]),
    }
