# core/metrics/segmentation.py
from __future__ import annotations

from typing import Dict, List, Optional, Tuple, Any
from collections import Counter
from pathlib import Path

import numpy as np
import cv2


# ------------------------------ I/O helpers ----------------------------------

def _load_mask_gray(path: str | Path) -> np.ndarray:
    """
    Load a single-channel mask as int32 labels.
    Assumes masks are stored as PNG/8-bit where pixel value is the class id (0..K-1).
    """
    p = str(path)
    m = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(f"Mask not found or cannot be read: {p}")
    return m.astype(np.int32, copy=False)


def _most_common_shape(shapes: List[Tuple[int, int]]) -> Tuple[int, int]:
    """Return the most frequent (H, W) shape; ties resolved by first occurrence."""
    ctr = Counter(shapes)
    return ctr.most_common(1)[0][0]


def _determine_target_shape(
    gt_paths: List[str],
    pr_paths: List[str],
    params: Optional[Dict[str, Any]],
) -> Tuple[int, int]:
    """
    Decide a common target (H, W) to which all masks will be resized.
    Priority:
      1) params['target_shape'] = [H, W]
      2) params['resize_policy'] in {'max','min','mode'} (default: 'max')
         - 'max'  -> (maxH, maxW)
         - 'min'  -> (minH, minW)
         - 'mode' -> most common shape across GT ∪ Pred
    """
    params = params or {}

    # Explicit target
    if "target_shape" in params and params["target_shape"]:
        H, W = [int(x) for x in params["target_shape"]]
        return (H, W)

    # Scan shapes once
    shapes: List[Tuple[int, int]] = []
    for p in gt_paths:
        m = _load_mask_gray(p)
        shapes.append((m.shape[0], m.shape[1]))
    for p in pr_paths:
        m = _load_mask_gray(p)
        shapes.append((m.shape[0], m.shape[1]))

    if not shapes:
        raise ValueError("No masks found to determine a target shape.")

    policy = str(params.get("resize_policy", "max")).lower()
    if policy == "mode":
        return _most_common_shape(shapes)
    if policy == "min":
        H = min(h for h, _ in shapes)
        W = min(w for _, w in shapes)
        return (H, W)

    # default: 'max'
    H = max(h for h, _ in shapes)
    W = max(w for _, w in shapes)
    return (H, W)


def _resize_mask_nn(mask: np.ndarray, target_hw: Tuple[int, int]) -> np.ndarray:
    """Resize a label mask using nearest-neighbor to preserve class ids."""
    th, tw = target_hw
    if mask.shape[:2] == (th, tw):
        return mask
    return cv2.resize(mask, (tw, th), interpolation=cv2.INTER_NEAREST)


def _stack_masks(
    paths: List[str],
    target_hw: Tuple[int, int],
) -> np.ndarray:
    """
    Read masks from paths and resize each to target_hw, then stack to (N, H, W).
    This removes the previous constraint that all inputs must share identical shape.
    """
    arrs: List[np.ndarray] = []
    for p in paths:
        m = _load_mask_gray(p)
        m = _resize_mask_nn(m, target_hw)
        arrs.append(m)
    if not arrs:
        raise ValueError("No masks to stack.")
    return np.stack(arrs, axis=0)  # (N, H, W), dtype=int32


# ------------------------------ metrics core ----------------------------------

def _pixel_accuracy(gt: np.ndarray, pr: np.ndarray) -> float:
    """
    Pixel Accuracy = correct / total over all pixels.
    Shapes: gt, pr -> (N, H, W) with integer labels.
    """
    if gt.shape != pr.shape:
        raise ValueError(f"Shape mismatch gt={gt.shape} vs pr={pr.shape}")
    correct = (gt == pr).sum(dtype=np.int64)
    total = gt.size
    return float(correct) / float(total) if total else 0.0


def _miou(gt: np.ndarray, pr: np.ndarray, num_classes: Optional[int] = None) -> float:
    """
    Mean IoU across classes present.
    num_classes:
      - if provided, use range(0, num_classes)
      - else, infer as max(label) + 1 across GT/PR
    """
    if gt.shape != pr.shape:
        raise ValueError(f"Shape mismatch gt={gt.shape} vs pr={pr.shape}")

    if num_classes is None:
        num_classes = int(max(int(gt.max(initial=0)), int(pr.max(initial=0))) + 1)

    ious: List[float] = []
    for c in range(num_classes):
        g = (gt == c)
        p = (pr == c)
        inter = (g & p).sum(dtype=np.int64)
        union = (g | p).sum(dtype=np.int64)
        if union > 0:
            ious.append(float(inter) / float(union))
    return float(np.mean(ious)) if ious else 0.0


# ------------------------------ public API ------------------------------------

def compute_metrics_from_config(
    y_true_paths: List[str],
    y_pred_paths: List[str],
    requested: List[str],
    params: Optional[Dict[str, Any]] = None,
) -> Dict[str, float]:
    """
    Compute segmentation metrics given lists of GT/PRED mask file paths.

    Resizes all masks (GT and PRED) to a common shape to support datasets
    where images/masks have different sizes across samples.

    Parameters (params):
      - target_shape: [H, W]  # explicit size to resize to (overrides all)
      - resize_policy: 'max' | 'min' | 'mode'  # default: 'max'
      - num_classes: int  # optional; if omitted, inferred from masks

    Supported metrics in `requested`:
      - 'pixel_accuracy'
      - 'miou'
    """
    params = params or {}
    if len(y_true_paths) != len(y_pred_paths):
        raise ValueError(f"GT/PRED length mismatch: {len(y_true_paths)} vs {len(y_pred_paths)}")

    # Decide a common canvas size
    target_hw = _determine_target_shape(y_true_paths, y_pred_paths, params)

    # Read & resize stacks
    gt_stack = _stack_masks(y_true_paths, target_hw)
    pr_stack = _stack_masks(y_pred_paths, target_hw)

    # Prepare outputs
    out: Dict[str, float] = {}
    req = [str(m).lower() for m in (requested or [])]
    ncls = params.get("num_classes", None)
    ncls = int(ncls) if ncls is not None else None

    if "pixel_accuracy" in req or "pa" in req:
        out["pixel_accuracy"] = _pixel_accuracy(gt_stack, pr_stack)

    if "miou" in req or "mean_iou" in req:
        out["miou"] = _miou(gt_stack, pr_stack, num_classes=ncls)

    return out
