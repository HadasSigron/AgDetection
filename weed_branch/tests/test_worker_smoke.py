import json
import os
from pathlib import Path
import numpy as np
from PIL import Image

import worker


class DummyONNXSegModel:
    """Replaces model_onnx.ONNXSegModel for fast / deterministic tests."""
    def __init__(self, onnx_path: str, providers=None):
        self.path = onnx_path

    def infer_mask_union(self, img_rgb: np.ndarray, input_size=(128, 128), conf_th=0.25, top_k=5):
        # Return a simple synthetic mask: a filled rectangle in the center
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
    """
    Smoke test for EvalWorker.run():
    - Creates two tiny image/mask pairs.
    - Patches ONNXSegModel -> DummyONNXSegModel
    - Calls worker.run() directly (no thread start)
    - Verifies summary.json exists with basic fields
    """
    # Create directories
    imgs_dir = tmp_path / "images"
    msks_dir = tmp_path / "masks"
    out_dir = tmp_path / "runs"
    imgs_dir.mkdir()
    msks_dir.mkdir()
    out_dir.mkdir()

    # Create 2 pairs: 001/002
    for i in [1, 2]:
        # image RGB 64x80
        img = np.zeros((64, 80, 3), dtype=np.uint8)
        img[..., 1] = 180  # greenish
        _save_rgb(imgs_dir / f"{i:03d}_image.png", img)

        # mask: a diagonal-ish area
        m = np.zeros((64, 80), dtype=bool)
        m[:, 20:40] = True
        _save_mask(msks_dir / f"{i:03d}_annotation.png", m)

    # Patch model_onnx.ONNXSegModel -> Dummy
    import model_onnx
    monkeypatch.setattr(model_onnx, "ONNXSegModel", DummyONNXSegModel, raising=True)

    w = worker.EvalWorker(
        onnx_path="fake.onnx",
        images_dir=str(imgs_dir),
        masks_dir=str(msks_dir),
        out_dir=str(out_dir),
        limit=None,
        conf=0.25,
        input_w=128,
        input_h=128,
        cancel_flag={"cancel": False}
    )

    # Run synchronously (avoid threading in test)
    w.run()

    # Find the created run folder and summary.json
    run_dirs = list(Path(out_dir).glob("*"))
    assert run_dirs, "No run directory created"
    run_dir = run_dirs[0]
    summary_path = run_dir / "summary.json"
    assert summary_path.exists(), "summary.json was not created"

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary.get("num_pairs") == 2
    assert "miou" in summary and summary["miou"] is not None
    assert 0.0 <= summary["miou"] <= 1.0
    assert "artifacts" in summary and "pred_masks" in summary["artifacts"]

    # Ensure predictions were saved
    preds_dir = Path(summary["artifacts"]["pred_masks"])
    pred_files = list(preds_dir.glob("*_pred.png"))
    assert len(pred_files) == 2, "Expected 2 predicted mask files"
