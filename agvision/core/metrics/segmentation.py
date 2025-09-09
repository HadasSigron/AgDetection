from __future__ import annotations
from typing import Dict, Optional
import numpy as np

def compute_per_class_iou_and_dice_batch(
    gt_masks: np.ndarray,
    pred_masks: np.ndarray,
    n_classes: Optional[int] = None,
) -> Dict[str, object]:
    """
    Compute per-class IoU and Dice for batches of integer masks.

    Args:
        gt_masks: (N, H, W) integer array (class ids starting at 0)
        pred_masks: (N, H, W) integer array
        n_classes: optional number of classes (if None infer from data)

    Returns:
        dict with keys:
          - "per_class_iou": {class -> float}
          - "per_class_dice": {class -> float}
          - "mean_iou": float
          - "mean_dice": float
    """
    if gt_masks.shape != pred_masks.shape:
        raise ValueError("gt_masks and pred_masks must have same shape")

    N = gt_masks.shape[0]
    if n_classes is None:
        n_classes = int(max(int(gt_masks.max()), int(pred_masks.max())) + 1) if N > 0 else 1

    eps = 1e-7
    per_class_iou = {}
    per_class_dice = {}

    for c in range(n_classes):
        gt_c = (gt_masks == c)
        pred_c = (pred_masks == c)

        inter = int(np.logical_and(gt_c, pred_c).sum())
        union = int(np.logical_or(gt_c, pred_c).sum())
        gt_sum = int(gt_c.sum())
        pred_sum = int(pred_c.sum())

        # IoU (Jaccard)
        if union == 0:
            iou = 1.0  # both empty => treat as perfect
        else:
            iou = float(inter) / (float(union) + eps)

        # Dice (F1)
        denom = gt_sum + pred_sum
        if denom == 0:
            dice = 1.0
        else:
            dice = (2.0 * float(inter)) / (float(denom) + eps)

        per_class_iou[c] = iou
        per_class_dice[c] = dice

    # mean across classes (including background class 0 by default).
    mean_iou = float(np.mean(list(per_class_iou.values()))) if per_class_iou else 0.0
    mean_dice = float(np.mean(list(per_class_dice.values()))) if per_class_dice else 0.0

    return {
        "per_class_iou": per_class_iou,
        "per_class_dice": per_class_dice,
        "mean_iou": mean_iou,
        "mean_dice": mean_dice,
    }
