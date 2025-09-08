from __future__ import annotations
import json
from pathlib import Path
import pytest
from PIL import Image


# Import works whether tests run from repo root or from inside agvision/
try:
    from core.runners.detector_runner import DetectorRunner
    from core.datasets.coco_detection import COCODetectionAdapter
except ModuleNotFoundError:
    from agvision.core.runners.detector_runner import DetectorRunner
    from agvision.core.datasets.coco_detection import COCODetectionAdapter




def _make_mini_coco(root: Path) -> tuple[str, str]:
    """
    Create a tiny COCO dataset structure under `root`:
    - images/ (with valid JPEG files)
    - annotations.json (images/categories/annotations)
    Returns: (images_dir, annotations_json) as strings.
    """
    images_dir = root / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    ann_json = root / "annotations.json"

    ann = {
        "info": {"description": "mini-coco for tests"},
        "licenses": [],
        "images": [
            {"id": 1, "file_name": "000001.jpg", "width": 640, "height": 480, "license": 0},
            {"id": 2, "file_name": "000002.jpg", "width": 640, "height": 480, "license": 0},
        ],
        "categories": [
            {"id": 1, "name": "weed"},
            {"id": 2, "name": "plant"},
            {"id": 3, "name": "fruit"},
        ],
        "annotations": [
            {"id": 101, "image_id": 1, "category_id": 1,
             "bbox": [50, 60, 80, 40], "area": 3200, "iscrowd": 0}
        ],
    }
    ann_json.write_text(json.dumps(ann), encoding="utf-8")

    # create small valid JPEGs (solid color)
    def _write_jpeg(p: Path, size=(640, 480), color=(0, 0, 0)):
        img = Image.new("RGB", size, color)
        img.save(p, format="JPEG", quality=85)

    _write_jpeg(images_dir / "000001.jpg", size=(640, 480), color=(0, 0, 0))
    _write_jpeg(images_dir / "000002.jpg", size=(640, 480), color=(10, 10, 10))

    return str(images_dir), str(ann_json)

class _CancelNever:
    def is_set(self) -> bool:  # Runner checks this flag during the loop
        return False


class _CancelImmediately:
    def is_set(self) -> bool:
        return True


def test_simulate_smoke(tmp_path: Path):
    """
    End-to-end simulate mode:
    - run DetectorRunner with SimulatedDetector
    - expect predictions.json + COCO metrics
    """
    images_dir, ann_json = _make_mini_coco(tmp_path / "mini_coco")
    ds = COCODetectionAdapter(images_dir, ann_json)

    cfg = {
        "domain": "P3",
        "benchmark_id": "bench01",
        "simulate": True,
        "batch_size": 1,
        "out_dir": None,  # let runner create runs/... structure
    }

    metrics, artifacts = DetectorRunner().run(ds, cfg, _CancelNever())
    assert "predictions_json" in artifacts
    assert Path(artifacts["predictions_json"]).exists()
    for k in ("mAP@0.5:0.95", "AP@0.5", "AP@0.75", "AR_all"):
        assert k in metrics


def test_eval_only(tmp_path: Path):
    """
    Eval-only mode:
    - provide ready-made predictions.json in COCO format
    - runner skips inference, computes COCO metrics only
    """
    images_dir, ann_json = _make_mini_coco(tmp_path / "mini_coco")
    ds = COCODetectionAdapter(images_dir, ann_json)

    preds = [
        {"image_id": 1, "category_id": 1, "bbox": [50, 60, 80, 40], "score": 0.9},
        {"image_id": 2, "category_id": 2, "bbox": [30, 40, 50, 30], "score": 0.7},
    ]
    preds_path = tmp_path / "predictions.json"
    preds_path.write_text(json.dumps(preds), encoding="utf-8")

    cfg = {
        "domain": "P3",
        "benchmark_id": "bench01",
        "predictions_json": str(preds_path),
        "out_dir": str(tmp_path / "run_out"),
    }

    metrics, artifacts = DetectorRunner().run(ds, cfg, _CancelNever())
    assert artifacts["predictions_json"] == str(preds_path)
    for k in ("mAP@0.5:0.95", "AP@0.5", "AP@0.75", "AR_all"):
        assert k in metrics


def test_cancel_early(tmp_path: Path):
    """
    Cancel behavior:
    - cancel_token.is_set() returns True immediately
    - runner should handle gracefully and still output artifacts/metrics
    """
    images_dir, ann_json = _make_mini_coco(tmp_path / "mini_coco")
    ds = COCODetectionAdapter(images_dir, ann_json)
    cfg = {"domain": "P3", "benchmark_id": "bench01", "simulate": True, "batch_size": 1}

    metrics, artifacts = DetectorRunner().run(ds, cfg, _CancelImmediately())
    assert "predictions_json" in artifacts
    for k in ("mAP@0.5:0.95", "AP@0.5", "AP@0.75", "AR_all"):
        assert k in metrics


@pytest.mark.skipif("YOLO_WEIGHTS" not in __import__("os").environ,
                    reason="Set YOLO_WEIGHTS env var to run this test")
def test_yolo_optional(tmp_path: Path):
    """
    Optional YOLO test:
    - runs only if YOLO_WEIGHTS env var is provided (path to .pt)
    """
    import os
    weights = os.environ["YOLO_WEIGHTS"]

    images_dir, ann_json = _make_mini_coco(tmp_path / "mini_coco")
    ds = COCODetectionAdapter(images_dir, ann_json)

    cfg = {
        "domain": "P3",
        "benchmark_id": "bench01",
        "model_path": weights,     # e.g., C:\weights\yolov8n.pt
        "conf_threshold": 0.25,
        "iou_threshold": 0.45,
        "imgsz": 640,
        "batch_size": 1,
        "out_dir": None,
    }

    metrics, artifacts = DetectorRunner().run(ds, cfg, _CancelNever())
    assert Path(artifacts["predictions_json"]).exists()
    for k in ("mAP@0.5:0.95", "AP@0.5", "AP@0.75", "AR_all"):
        assert k in metrics
