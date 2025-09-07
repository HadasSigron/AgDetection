import numpy as np
import tempfile
import os
from agvision.core.runners.segmenter_runner import SegmenterRunner

class DummyDataset:
    """
    Iterable dataset yielding dicts with 'image','mask','id'
    Creates 3 small samples 32x32 with simple shapes.
    """
    def __iter__(self):
        for i in range(3):
            img = np.zeros((32,32,3), dtype=np.uint8)
            mask = np.zeros((32,32), dtype=np.uint8)
            # draw a square of class 1 that shifts with i
            mask[8+i:16+i, 8+i:16+i] = 1
            img[8+i:16+i, 8+i:16+i] = [100+i*20, 50, 200]
            yield {"image": img, "mask": mask, "id": f"img{i}"}

class IdentityModel:
    """A dummy model that returns the input image's bright square as class 1 mask."""
    def predict(self, images):
        # images: B,H,W,C
        preds = []
        for img in images:
            # simple threshold on red channel for demo
            mask = (img[:,:,0] > 50).astype(np.uint8)
            # reduce to binary classes 0/1
            preds.append(mask)
        return np.stack(preds, axis=0)

def test_segmenter_runner_smoke(tmp_path):
    ds = DummyDataset()
    model = IdentityModel()
    runner = SegmenterRunner()
    cfg = {
        "model": model,
        "device": "cpu",
        "batch_size": 2,
        "output_root": str(tmp_path / "runs_test"),
        "n_classes": 2
    }
    metrics, artifacts = runner.run(ds, cfg, cancel_token=None)
    assert "mean_iou" in metrics
    assert metrics["n_samples"] == 3
    # ensure artifacts saved
    preds_dir = artifacts["predicted_masks_dir"]
    overlays_dir = artifacts["overlays_dir"]
    assert os.path.isdir(preds_dir)
    assert os.path.isdir(overlays_dir)
    # check at least one file exists
    assert len(os.listdir(preds_dir)) >= 1
    assert len(os.listdir(overlays_dir)) >= 1
