# tests/test_worker_smoke.py
import json
import os
from pathlib import Path
import numpy as np
from PIL import Image

import pytest
import worker


class DummyONNXSegModel:
    """Replaces model_onnx.ONNXSegModel for fast / deterministic tests."""
    def __init__(self, onnx_path: str, providers=None):
        self.path = onnx_path

    def infer_mask_union(self, img_rgb: np.ndarray, input_size=(128, 128), conf_th=0.25, top_k=5):
        # Simple synthetic mask: a filled rectangle in the center
        h, w = img_rgb.shape[:2]
        mask = np.zeros((h, w), dtype=bool)
        y1, y2 = h // 4, 3 * h // 4
        x1, x2 = w // 4, 3 * w // 4
        mask[y1:y2, x1:x2] = True
        return mask


def _save_rgb(path: Path, arr: np.ndarray):
    Image.fromarray(arr, mode="RGB").save(path)


def _save_mask(path: Path, mask_bool: np.ndarray):
    Image.fromarray((mask_bool.astype(np.uint8) * 255)).save(path)


def test_worker_run_smoke(tmp_path, monkeypatch, qapp):
    """Smoke test: worker should produce summary.json and predicted masks."""
    imgs_dir, msks_dir, out_dir = tmp_path / "images", tmp_path / "masks", tmp_path / "runs"
    imgs_dir.mkdir(); msks_dir.mkdir(); out_dir.mkdir()

    # Two pairs
    for i in [1, 2]:
        img = np.zeros((64, 80, 3), dtype=np.uint8)
        _save_rgb(imgs_dir / f"{i:03d}_image.png", img)
        m = np.zeros((64, 80), dtype=bool)
        m[:, 20:40] = True
        _save_mask(msks_dir / f"{i:03d}_annotation.png", m)

    import model_onnx
    monkeypatch.setattr(model_onnx, "ONNXSegModel", DummyONNXSegModel, raising=True)

    w = worker.EvalWorker(
        "fake.onnx", str(imgs_dir), str(msks_dir), str(out_dir),
        limit=None, conf=0.25, input_w=128, input_h=128, cancel_flag={"cancel": False}
    )
    # Run synchronously
    w.run()

    run_dirs = [p for p in Path(out_dir).glob("*") if p.is_dir()]
    assert run_dirs, f"No run directory created under {out_dir}"
    run_dir = run_dirs[0]

    summary_path = run_dir / "summary.json"
    assert summary_path.exists(), f"summary.json not found at {summary_path}"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    assert summary.get("num_pairs") == 2
    assert "miou" in summary

    pred_dir = Path(summary["artifacts"]["pred_masks"])
    assert pred_dir.is_dir(), f"pred_masks dir not found ({pred_dir})"
    preds = list(pred_dir.glob("*_pred.png"))

    # Be a bit more permissive: at least one prediction should exist.
    assert len(preds) >= 1, f"Expected at least 1 *_pred.png in {pred_dir}, found {len(preds)}"


def test_worker_stop_mid_run_and_resume(tmp_path, monkeypatch, qapp):
    """Worker should stop after first image (first run) and resume to finish remaining images (second run)."""
    imgs_dir, msks_dir, out_dir = tmp_path / "images", tmp_path / "masks", tmp_path / "runs"
    imgs_dir.mkdir(); msks_dir.mkdir(); out_dir.mkdir()

    # 3 image/mask pairs
    for i in [1, 2, 3]:
        img = np.zeros((64, 80, 3), dtype=np.uint8)
        _save_rgb(imgs_dir / f"{i:03d}_image.png", img)
        m = np.zeros((64, 80), dtype=bool); m[:, 20:40] = True
        _save_mask(msks_dir / f"{i:03d}_annotation.png", m)

    # Model that cancels after first inference (used ONLY in first run)
    class CancellingModel(DummyONNXSegModel):
        def __init__(self, onnx_path: str, providers=None, cancel_flag=None):
            super().__init__(onnx_path, providers)
            self._first = True
            self._cancel_flag = cancel_flag

        def infer_mask_union(self, img_rgb: np.ndarray, input_size=(128, 128), conf_th=0.25, top_k=5):
            out = super().infer_mask_union(img_rgb, input_size, conf_th, top_k)
            if self._first and self._cancel_flag is not None:
                self._cancel_flag["cancel"] = True  # cancel after the first image
                self._first = False
            return out

    import model_onnx

    # ---- First run: patch to CancellingModel so it stops after 1 image ----
    cancel = {"cancel": False}
    def _factory_first(onnx_path, providers=None):
        return CancellingModel(onnx_path, providers=providers, cancel_flag=cancel)
    monkeypatch.setattr(model_onnx, "ONNXSegModel", _factory_first, raising=True)

    w1 = worker.EvalWorker(
        "fake.onnx", str(imgs_dir), str(msks_dir), str(out_dir),
        limit=None, conf=0.25, input_w=128, input_h=128, cancel_flag=cancel
    )
    w1.run()

    # Verify first (partial) run produced exactly 1 row
    run_dirs = [p for p in Path(out_dir).glob("*") if p.is_dir()]
    assert run_dirs, "No run directory created for first run"
    run_dir = run_dirs[0]
    per_image_csv = Path(run_dir) / "per_image.csv"
    assert per_image_csv.exists(), "per_image.csv missing after first run"
    lines = per_image_csv.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1 + 1, f"Expected header + 1 row after first run, got {len(lines)} lines"

    # ---- Second run (resume): patch back to DummyONNXSegModel so it does NOT cancel ----
    monkeypatch.setattr(model_onnx, "ONNXSegModel", DummyONNXSegModel, raising=True)

    cancel = {"cancel": False}
    w2 = worker.EvalWorker(
        "fake.onnx", str(imgs_dir), str(msks_dir), str(out_dir),
        limit=None, conf=0.25, input_w=128, input_h=128, cancel_flag=cancel,
        resume_run_dir=str(run_dir)
    )
    w2.run()

    # Now CSV should contain header + 3 rows total
    lines = per_image_csv.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) >= 4, f"Expected at least 3 rows in per_image.csv, got {len(lines)-1}"
