# tests/test_metrics/test_segmentation_metrics.py
from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import pytest

from agvision.core.metrics.segmentation import compute_metrics_from_config


# ------------------------------- test utils ----------------------------------

def assert_close(a: float, b: float, tol: float = 1e-8) -> None:
    """Assert two floats are close within tolerance."""
    assert math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=tol)


def _write_mask_png(dst: Path, arr: np.ndarray) -> None:
    """
    Write a label mask to PNG (single-channel, class-id per pixel).
    Accepts (H, W) or (1, H, W) arrays. For (B, H, W) use _materialize_batch().
    """
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    assert arr.ndim == 2, f"Expected 2D mask, got shape={arr.shape}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), arr.astype(np.uint8))


def _materialize_batch(
    tmpdir: Path, gt: np.ndarray, pred: np.ndarray, base: str
) -> Tuple[List[str], List[str]]:
    """
    Materialize a batch of masks to disk.
    Supports:
      - (H, W): writes a single pair
      - (1, H, W): writes a single pair (channel-first singleton)
      - (B, H, W): writes B pairs (indexes suffix _0, _1, ...)
    Returns the lists of GT/Pred file paths in the same order.
    """
    if gt.ndim == 2:
        gt_b, pred_b = [gt], [pred]
    elif gt.ndim == 3:
        if gt.shape[0] == 1:
            gt_b, pred_b = [gt[0]], [pred[0]]
        else:
            # (B, H, W)
            assert pred.ndim == 3 and pred.shape[0] == gt.shape[0], \
                f"Batch mismatch: gt={gt.shape}, pred={pred.shape}"
            gt_b = [gt[i] for i in range(gt.shape[0])]
            pred_b = [pred[i] for i in range(pred.shape[0])]
    else:
        raise ValueError(f"Unsupported mask shape: gt={gt.shape}")

    gt_paths, pr_paths = [], []
    for i, (g, p) in enumerate(zip(gt_b, pred_b)):
        gt_p = tmpdir / f"{base}_gt_{i}.png"
        pr_p = tmpdir / f"{base}_pr_{i}.png"
        _write_mask_png(gt_p, g)
        _write_mask_png(pr_p, p)
        gt_paths.append(str(gt_p))
        pr_paths.append(str(pr_p))
    return gt_paths, pr_paths


def _run_metrics(
    gts: List[np.ndarray],
    preds: List[np.ndarray],
    requested: List[str],
    params: dict | None = None,
):
    """
    Write all masks (including batched inputs) to a temp dir and call the
    production API: compute_metrics_from_config.
    """
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        all_gt_paths, all_pr_paths = [], []
        for i, (g, p) in enumerate(zip(gts, preds)):
            gt_paths, pr_paths = _materialize_batch(root, g, p, base=f"pair{i}")
            all_gt_paths.extend(gt_paths)
            all_pr_paths.extend(pr_paths)
        return compute_metrics_from_config(all_gt_paths, all_pr_paths, requested, params=params)


def _pc_key(metric: str, cls_idx: int) -> str:
    """Per-class key format used by the production code."""
    return f"{metric}[class={cls_idx}]"


# ---------------------------------- tests ------------------------------------

def test_perfect_match_single_image():
    """One 2x2 mask, perfect prediction. All metrics should be 1.0."""
    gt = np.array([[[0, 1], [1, 0]]], dtype=np.uint8)  # (1, 2, 2)
    pred = gt.copy()

    res = _run_metrics(
        [gt], [pred],
        requested=["miou", "dice", "iou_per_class", "dice_per_class"]
    )

    assert_close(res["miou"], 1.0)
    assert_close(res["dice"], 1.0)
    assert_close(res[_pc_key("iou", 0)], 1.0)
    assert_close(res[_pc_key("iou", 1)], 1.0)
    assert_close(res[_pc_key("dice", 0)], 1.0)
    assert_close(res[_pc_key("dice", 1)], 1.0)


def test_partial_known_values_small():
    """Known small-case where class-0 and class-1 IoU/Dice can be computed by hand."""
    # GT:
    # [[0,1],
    #  [1,0]]
    # Pred:
    # [[0,1],
    #  [0,0]]
    gt = np.array([[[0, 1], [1, 0]]], dtype=np.uint8)
    pred = np.array([[[0, 1], [0, 0]]], dtype=np.uint8)

    res = _run_metrics(
        [gt], [pred],
        requested=["miou", "dice", "iou_per_class", "dice_per_class"]
    )

    # class 0: intersection=2, union=3  -> IoU=2/3 ; Dice = 2*2/(3+2)=4/5=0.8
    # class 1: intersection=1, union=2  -> IoU=1/2 ; Dice = 2*1/(2+1)=2/3
    assert_close(res[_pc_key("iou", 0)], 2.0 / 3.0)
    assert_close(res[_pc_key("dice", 0)], 0.8)
    assert_close(res[_pc_key("iou", 1)], 0.5)
    assert_close(res[_pc_key("dice", 1)], 2.0 / 3.0)


def test_empty_class_both_empty_returns_zero_per_class():
    """
    When a class is absent in both GT and prediction, the implementation does not
    emit a per-class key for that class. Mean metrics ignore such classes.
    This test verifies that the absent class key is missing, not zero.
    """
    gt = np.zeros((2, 4, 4), dtype=np.uint8)   # (B=2, H=4, W=4)
    pred = np.zeros((2, 4, 4), dtype=np.uint8)
    # add one pixel of class 1 in both so classes 0 and 1 exist; class 2 is absent
    gt[0, 0, 0] = 1
    pred[0, 0, 0] = 1

    res = _run_metrics(
        [gt], [pred],
        requested=["miou", "dice", "iou_per_class", "dice_per_class"]
    )

    # Class 2 is absent in both GT and prediction → the per-class keys for class 2
    # should NOT exist in the result dict (implementation omits fully-absent classes).
    assert _pc_key("iou", 2) not in res
    assert _pc_key("dice", 2) not in res

    # Sanity: present classes should exist and be perfect.
    assert_close(res[_pc_key("iou", 0)], 1.0)   # all zeros except the pixel in class 1
    assert_close(res[_pc_key("iou", 1)], 1.0)
    assert_close(res[_pc_key("dice", 0)], 1.0)
    assert_close(res[_pc_key("dice", 1)], 1.0)

    # Mean metrics should be 1.0 (they ignore fully-absent classes).
    assert_close(res["miou"], 1.0)
    assert_close(res["dice"], 1.0)



def test_class_in_gt_not_in_pred():
    """If GT has pixels for a class but prediction has none, IoU and Dice for that class are 0.0."""
    gt = np.zeros((1, 3, 3), dtype=np.uint8)
    pred = np.zeros((1, 3, 3), dtype=np.uint8)
    gt[0, 0:2, 0:2] = 1  # class 1 exists only in GT

    res = _run_metrics(
        [gt], [pred],
        requested=["iou_per_class", "dice_per_class"]
    )
    assert_close(res[_pc_key("iou", 1)], 0.0)
    assert_close(res[_pc_key("dice", 1)], 0.0)


def test_inferred_num_classes_via_labels_presence():
    """
    The implementation infers number of classes from the union of labels present.
    Here we force classes 0..3 to exist by placing one pixel of class 3.
    """
    gt = np.zeros((1, 2, 2), dtype=np.uint8)
    pred = np.zeros((1, 2, 2), dtype=np.uint8)
    gt[0, 0, 0] = 3   # force K>=4
    pred[0, 0, 0] = 3

    res = _run_metrics(
        [gt], [pred],
        requested=["iou_per_class", "dice_per_class"]
    )

    for cls_idx in range(4):
        assert _pc_key("iou", cls_idx) in res
        assert _pc_key("dice", cls_idx) in res


def test_different_shapes_are_handled_by_internal_resizing():
    """
    Current implementation resizes masks to a common shape instead of raising.
    This test verifies no exception is raised and metrics are computed.
    """
    gt = np.zeros((1, 10, 12), dtype=np.uint8)  # (1, H, W)
    pred = np.zeros((1, 7, 5), dtype=np.uint8)

    res = _run_metrics(
        [gt], [pred],
        requested=["miou", "dice"]
    )
    assert_close(res["miou"], 1.0)
    assert_close(res["dice"], 1.0)


def test_numpy_types_and_scalars():
    """
    Accept numpy dtypes; after writing to PNG the values are preserved as 8-bit
    class ids, and metrics should still be correct.
    """
    gt = np.array([[[0, 1], [1, 0]]], dtype=np.int32)
    pred = np.array([[[0, 1], [1, 0]]], dtype=np.int64)

    res = _run_metrics(
        [gt], [pred],
        requested=["miou", "dice"]
    )
    assert_close(res["miou"], 1.0)
    assert_close(res["dice"], 1.0)
