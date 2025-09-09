from __future__ import annotations
from pathlib import Path
from typing import Dict, Any, Iterable, List
import json
import math
import os
import numpy as np

from agvision.core.runners.segmenter_runner import SegmenterRunner

# ---------- Helpers ----------

def norm_result(res) -> Dict[str, Dict]:
    """
    Normalize runner result to a dict with keys 'metrics' and 'artifacts'.
    Supports both tuple (metrics, artifacts) and dict {'metrics','artifacts'}.
    """
    if isinstance(res, tuple) and len(res) == 2:
        metrics, artifacts = res
        return {"metrics": metrics, "artifacts": artifacts}
    if isinstance(res, dict) and "metrics" in res and "artifacts" in res:
        return res
    raise AssertionError("Unexpected runner result type. Expected tuple or dict with 'metrics'/'artifacts'.")

def count_pngs(folder: str) -> int:
    if not os.path.isdir(folder):
        return 0
    return len([p for p in os.listdir(folder) if p.lower().endswith(".png")])

# ---------- Toy dataset / models ----------

class ToySegmentationDataset:
    """
    Minimal in-memory segmentation adapter for tests.
    Yields dicts {'id','image','mask'}.
    """
    def __init__(self, n: int, h: int = 16, w: int = 16):
        self._items = []
        for i in range(n):
            # image arbitrary (uint8 HxWx3)
            img = np.zeros((h, w, 3), dtype=np.uint8)
            # create a small square mask that moves with i
            mask = np.zeros((h, w), dtype=np.uint8)
            x0 = (i * 2) % (w - 4)
            y0 = (i * 2) % (h - 4)
            mask[y0 : y0 + 4, x0 : x0 + 4] = 1
            self._items.append({"id": f"img{i}", "image": img, "mask": mask})

    def __iter__(self) -> Iterable[Dict[str, Any]]:
        for s in self._items:
            yield s

    def size(self) -> int:
        return len(self._items)

class IdentitySegmenter:
    """Predict exactly the ground-truth mask if present in input (for tests)."""
    def predict(self, images):
        # images here are arrays; for the identity we return zero masks of proper shape
        preds = []
        for img in images:
            h, w = img.shape[0], img.shape[1]
            # simple rule: return zeros (used in some tests) or a shape-appropriate array
            preds.append(np.zeros((h, w), dtype=np.uint8))
        return np.stack(preds, axis=0)

class ModelFromGT:
    """Test model that returns a pre-specified list of masks in sequence across predict calls."""
    def __init__(self, masks_list):
        # store masks as uint8 arrays
        self._masks = [m.astype(np.uint8) for m in masks_list]
        self._pos = 0

    def predict(self, images):
        # Return masks in order, advancing internal index so batches align with dataset order.
        out = []
        B = len(images)
        for i in range(B):
            out.append(self._masks[self._pos % len(self._masks)])
            self._pos += 1
        return np.stack(out, axis=0)

# ---------- Tests ----------

def test_simulate_run_artifacts_and_metrics(tmp_path: Path):
    """
    If model predicts exactly the GT masks, IoU and Dice should be 1.0 for all classes.
    Also ensure artifacts (predicted masks + overlays) are created.
    """
    ds = ToySegmentationDataset(n=3, h=16, w=16)
    # Create a model that reproduces GT: build masks from dataset
    gt_masks = [item["mask"] for item in ds]
    model = ModelFromGT(gt_masks)

    runner = SegmenterRunner()
    cfg = {"model": model, "device": "cpu", "batch_size": 2, "output_root": str(tmp_path / "runs")}
    class Cancel:
        def is_set(self): return False

    res = runner.run(ds, cfg, Cancel())
    result = norm_result(res)

    metrics = result["metrics"]
    artifacts = result["artifacts"]

    assert metrics["n_samples"] == ds.size()
    # mean metrics should be perfect
    assert math.isclose(metrics["mean_iou"], 1.0, rel_tol=1e-6)
    assert math.isclose(metrics["mean_dice"], 1.0, rel_tol=1e-6)
    # artifact dirs exist and contain same number of pngs as samples
    pred_dir = artifacts["predicted_masks_dir"]
    ov_dir = artifacts["overlays_dir"]
    assert os.path.isdir(pred_dir)
    assert os.path.isdir(ov_dir)
    assert count_pngs(pred_dir) == ds.size()
    # overlays saved as jpg (runner uses .jpg); check overlay files exist
    assert len([f for f in os.listdir(ov_dir) if f.lower().endswith(".jpg")]) == ds.size()

def test_eval_known_values_single_image(tmp_path: Path):
    """
    Test known IoU/Dice values for a single small image (2x2) with two classes (0,1).
    Uses one sample where we can compute IoU/Dice manually and compare.
    """
    # Ground truth and prediction as in the analysis:
    # GT = [[0,1],
    #       [1,0]]
    # P  = [[0,1],
    #       [0,0]]
    gt = np.array([[0,1],[1,0]], dtype=np.uint8)
    pred = np.array([[0,1],[0,0]], dtype=np.uint8)

    # create dataset with single item; image dummy 2x2x3
    img = np.zeros((2,2,3), dtype=np.uint8)
    ds = [{"id": "one", "image": img, "mask": gt}]

    model = ModelFromGT([pred])  # will return pred for the single item

    runner = SegmenterRunner()
    cfg = {"model": model, "device": "cpu", "batch_size": 1, "output_root": str(tmp_path / "runs")}
    class Cancel:
        def is_set(self): return False

    res = runner.run(ds, cfg, Cancel())
    result = norm_result(res)
    metrics = result["metrics"]

    # expected per-class calculations (from reasoning):
    # class0: IoU = 2/3, Dice = 0.8
    # class1: IoU = 1/2, Dice = 2/3
    expected_mean_iou = (2.0/3.0 + 0.5) / 2.0
    expected_mean_dice = (0.8 + (2.0/3.0)) / 2.0

    assert math.isclose(metrics["mean_iou"], expected_mean_iou, rel_tol=1e-6, abs_tol=1e-8)
    assert math.isclose(metrics["mean_dice"], expected_mean_dice, rel_tol=1e-6, abs_tol=1e-8)

def test_cancel_midway_skips_partial_batch(tmp_path: Path):
    """
    Cancelling mid-run should stop before flushing a non-full batch.
    So saved predicted masks should be >0, < dataset size and a multiple of batch_size.
    """
    n = 7
    bs = 3
    ds = ToySegmentationDataset(n=n, h=8, w=8)
    # Use a trivial model returning zeros masks (predictable)
    model = IdentitySegmenter()
    runner = SegmenterRunner()
    cfg = {"model": model, "device": "cpu", "batch_size": bs, "output_root": str(tmp_path / "runs")}

    class Cancel:
        def __init__(self, allowed_checks: int):
            self.calls = 0
            self.allowed = allowed_checks
        def is_set(self):
            self.calls += 1
            return self.calls > self.allowed

    # allowed_checks tuned so that cancellation happens mid-run (after some batches)
    # with bs=3 and n=7 there are 3 loop iterations (3,3,1) — use 2 so cancel occurs before the partial batch
    res = runner.run(ds, cfg, Cancel(allowed_checks=2))
    result = norm_result(res)
    artifacts = result["artifacts"]
    pred_dir = artifacts["predicted_masks_dir"]
    # count saved masks
    saved = count_pngs(pred_dir)
    assert saved > 0
    assert saved < n
    assert saved % bs == 0
