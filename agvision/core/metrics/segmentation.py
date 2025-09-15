from __future__ import annotations



import numpy as np
from pathlib import Path
from typing import Dict, List, Sequence, Optional, Union, Any
from PIL import Image

# existing import (your function above this block is assumed available):
# from .segmentation import compute_per_class_iou_and_dice_batch
# If this file is itself `segmentation.py`, the function is already in scope.


PathLike = Union[str, Path]


def _load_mask_as_int_array(p: PathLike) -> np.ndarray:
    """
    Load a mask image from disk as an integer numpy array (H, W).

    Assumptions:
      - The mask is a single-channel file (palette or grayscale) where pixel
        values encode class ids in [0..255].
    """
    img = Image.open(p)
    # Keep palette indices if any; otherwise fall back to 8-bit grayscale.
    if img.mode not in ("P", "L"):
        img = img.convert("L")
    arr = np.array(img)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D mask at {p!s}, got shape={arr.shape}")
    # Use a wider integer dtype internally to avoid overflow in ops.
    return arr.astype(np.int32, copy=False)


def _stack_masks(paths: Sequence[PathLike]) -> np.ndarray:
    """
    Load a sequence of mask paths into an (N, H, W) integer array.
    All masks must share the same spatial shape.
    """
    arrays: List[np.ndarray] = []
    H: Optional[int] = None
    W: Optional[int] = None
    for p in paths:
        a = _load_mask_as_int_array(p)
        if H is None:
            H, W = a.shape
        else:
            if a.shape != (H, W):
                raise ValueError(
                    f"All masks must have the same shape. Expected {(H, W)}, got {a.shape} at {p!s}"
                )
        arrays.append(a)
    if not arrays:
        return np.zeros((0, 1, 1), dtype=np.int32)
    return np.stack(arrays, axis=0)  # (N, H, W)


def compute_metrics_from_config(
    y_true_paths: Sequence[PathLike],
    y_pred_paths: Sequence[PathLike],
    *,
    requested: Sequence[str],
    n_classes: Optional[int] = None,
    strict: bool = True,
    **_: Any,
) -> Dict[str, object]:
    """
    Compute exactly the segmentation metrics requested by the config, using
    file paths to GT and prediction masks.

    Args:
        y_true_paths: list of ground-truth mask file paths (aligned with preds)
        y_pred_paths: list of predicted mask file paths (aligned with GT)
        requested: list of metric names to compute (case-insensitive).
                   Supported names and aliases:
                     - "miou", "mean_iou"
                     - "mdice", "mean_dice", "dice" (alias to mean_dice)
                     - "per_class_iou"
                     - "per_class_dice"
        n_classes: optional explicit number of classes; if None inferred.
        strict: if True, unknown metric names raise ValueError;
                if False, unknown names are ignored.

    Returns:
        dict mapping metric name -> value
          - mean metrics are floats
          - per-class metrics are dict[int -> float]
    """
    if len(y_true_paths) != len(y_pred_paths):
        raise ValueError("y_true_paths and y_pred_paths must have the same length")

    # Load masks into integer tensors (N, H, W)
    gt = _stack_masks(y_true_paths)
    pr = _stack_masks(y_pred_paths)

    if gt.shape != pr.shape:
        raise ValueError(f"Shape mismatch GT{gt.shape} vs Pred{pr.shape}")

    # Delegate to your existing batch metric
    base = compute_per_class_iou_and_dice_batch(gt, pr, n_classes=n_classes)
    # base keys: "per_class_iou", "per_class_dice", "mean_iou", "mean_dice"

    # Normalize/alias requested names
    name_map = {
        "miou": "mean_iou",
        "mean_iou": "mean_iou",
        "dice": "mean_dice",       # alias for convenience
        "mdice": "mean_dice",
        "mean_dice": "mean_dice",
        "per_class_iou": "per_class_iou",
        "per_class_dice": "per_class_dice",
    }

    out: Dict[str, object] = {}
    for raw in requested:
        key = (raw or "").strip().lower()
        if key not in name_map:
            if strict:
                raise ValueError(f"Unknown segmentation metric requested: {raw!r}")
            continue
        src = name_map[key]
        out[key] = base[src]

    return out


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
