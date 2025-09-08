"""Detection metrics (placeholder)."""
from __future__ import annotations
from typing import Dict, List

def evaluate_coco(coco_gt, predictions_json: str, img_ids: List[int] | None = None) -> Dict[str, float]:
    """Compute COCO metrics (bbox) using pycocotools.COCOeval."""
    from pycocotools.cocoeval import COCOeval
    coco_dt = coco_gt.loadRes(predictions_json)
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
