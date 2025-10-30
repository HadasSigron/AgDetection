# tests/test_runners/test_segmenter_runner.py
from __future__ import annotations
"""
SegmenterRunner tests aligned to the current implementation.

Key points:
- Eval-only is triggered by cfg.eval.params['predictions_json'] (a JSON list of {id, mask}).
- Dataset items must provide: {'id', 'path', 'mask_path'}.
- We set cfg.eval.params['out_dir'] to avoid reporter.make_run_dir dependency.
- ModelConfig.format must be the string "script" to pass schema normalization.
- No model loading happens in these tests.
"""

import json
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
from PIL import Image
import pytest

from agvision.core.runners.segmenter_runner import SegmenterRunner
from agvision.core.config.schema import (
    AppConfig, TaskType, Domain,
    DatasetConfig, DatasetKind,
    ModelConfig, EvalConfig, PathsConfig, LoggingConfig
)


# ----------------------------- helpers ---------------------------------

class _EvalOnlyDataset:
    """
    Minimal dataset adapter for the runner. Yields dicts with:
      - id:        int or str (we'll use int)
      - path:      str (image file path)
      - mask_path: str (ground-truth mask file path)
    """
    def __init__(self, samples: List[Dict[str, Any]]):
        self._samples = samples

    def __iter__(self):
        return iter(self._samples)

    # If your runner ever probes for as_dataloader, it's safe not to implement here.


def _save_png(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.astype(np.uint8)).save(str(path))


def _mk_app_config(tmp_root: Path) -> AppConfig:
    """
    Build a minimal, valid AppConfig that your runner accepts.
    NOTE: ModelConfig.format is the *string* "script".
    """
    ds = DatasetConfig(
        kind=DatasetKind.masks_segmentation,
        root=tmp_root,  # not used directly by these tests
        img_dir="images",
    )
    model = ModelConfig(
        format="script",     # IMPORTANT: string, not Enum
        extra={"script_path": str(tmp_root / "unused.py"), "entrypoint": "build"},
        num_classes=2,
    )
    eval_cfg = EvalConfig(
        metrics=["miou", "dice"],
        params={
            "out_dir": str(tmp_root / "out"),   # avoid reporter.make_run_dir
            "no_write": True,                   # don't persist overlays etc.
            "save_artifacts": True,
        },
    )
    paths = PathsConfig()     # defaults okay
    log_cfg = LoggingConfig() # defaults okay

    return AppConfig(
        task=TaskType.segmentation,
        domain=Domain.weeds,
        benchmark_name="unit-test-bench",
        dataset=ds,
        model=model,
        eval=eval_cfg,
        paths=paths,
        logging=log_cfg,
    )


def _write_predictions_json(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")


# ----------------------------- tests -----------------------------------

def test_eval_only_two_samples_perfect(tmp_path: Path):
    """
    Eval-only with two samples and perfect predictions -> mean IoU/Dice = 1.0
    """
    # Create two RGB images and their GT masks on disk
    img1 = np.zeros((8, 8), dtype=np.uint8); img1[0:4, :] = 255  # top half bright
    img2 = np.zeros((8, 8), dtype=np.uint8); img2[:, 4:8] = 255  # right half bright
    gt1 = (img1 > 0).astype(np.uint8)
    gt2 = (img2 > 0).astype(np.uint8)
    rgb1 = np.stack([img1, np.zeros_like(img1), np.zeros_like(img1)], axis=2)
    rgb2 = np.stack([img2, np.zeros_like(img2), np.zeros_like(img2)], axis=2)

    img_dir = tmp_path / "images"
    gt_dir  = tmp_path / "gts"
    p_img1, p_img2 = img_dir / "101.png", img_dir / "102.png"
    p_gt1,  p_gt2  = gt_dir  / "101.png", gt_dir  / "102.png"
    _save_png(p_img1, rgb1)
    _save_png(p_img2, rgb2)
    _save_png(p_gt1, gt1)
    _save_png(p_gt2, gt2)

    # Dataset yields the exact keys your runner expects
    ds = _EvalOnlyDataset([
        {"id": 101, "path": str(p_img1), "mask_path": str(p_gt1)},
        {"id": 102, "path": str(p_img2), "mask_path": str(p_gt2)},
    ])

    # Predictions JSON (eval-only trigger): perfect predictions
    pred_dir = tmp_path / "preds"
    p_pr1, p_pr2 = pred_dir / "101.png", pred_dir / "102.png"
    _save_png(p_pr1, gt1)
    _save_png(p_pr2, gt2)
    preds_json = tmp_path / "predictions.json"
    _write_predictions_json(preds_json, [
        {"id": 101, "mask": str(p_pr1)},
        {"id": 102, "mask": str(p_pr2)},
    ])

    cfg = _mk_app_config(tmp_path)
    cfg.eval.params["predictions_json"] = str(preds_json)  # <-- the key your runner checks

    res = SegmenterRunner().run(ds, cfg)
    assert "metrics" in res and "artifacts" in res

    m = res["metrics"]
    # Depending on your compute_metrics_from_config, keys are 'miou'/'dice' (lowercase)
    assert pytest.approx(m.get("miou", 0.0), rel=1e-6) == 1.0
    assert pytest.approx(m.get("dice", 0.0), rel=1e-6) == 1.0


def test_eval_only_single_sample_perfect(tmp_path: Path):
    """
    Single-sample eval-only; mean IoU/Dice = 1.0
    """
    img = np.zeros((6, 6), dtype=np.uint8); img[2:, :] = 255
    gt  = (img > 0).astype(np.uint8)
    rgb = np.stack([img, np.zeros_like(img), np.zeros_like(img)], axis=2)

    p_img = tmp_path / "images" / "200.png"
    p_gt  = tmp_path / "gts"    / "200.png"
    _save_png(p_img, rgb)
    _save_png(p_gt,  gt)

    ds = _EvalOnlyDataset([
        {"id": 200, "path": str(p_img), "mask_path": str(p_gt)},
    ])

    p_pr  = tmp_path / "preds" / "200.png"
    _save_png(p_pr, gt)
    preds_json = tmp_path / "predictions.json"
    _write_predictions_json(preds_json, [{"id": 200, "mask": str(p_pr)}])

    cfg = _mk_app_config(tmp_path)
    cfg.eval.params["predictions_json"] = str(preds_json)

    res = SegmenterRunner().run(ds, cfg)
    m = res["metrics"]
    assert pytest.approx(m.get("miou", 0.0), rel=1e-6) == 1.0
    assert pytest.approx(m.get("dice", 0.0), rel=1e-6) == 1.0
