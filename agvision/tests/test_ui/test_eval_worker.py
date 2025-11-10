# -*- coding: utf-8 -*-
from pathlib import Path
import os
import json
from PIL import Image
import time
import yaml

<<<<<<< HEAD
from ui.workers.eval_worker import EvalWorker, WorkerSignals
from agvision.core.background.cancel_token import CancelToken
=======
from agvision.ui.workers.eval_worker import EvalWorker, WorkerSignals
from agvision.core.background.cancel_token import CancelToken
>>>>>>> 258e2d9dd80d5f7580032940f87c19546f317e49


def test_eval_worker_signals(qtbot, monkeypatch):
    # Speed up: patch time.sleep to no-op
    monkeypatch.setattr(time, "sleep", lambda *_: None)

    # Create test data directory and sample image
    os.makedirs("data/images", exist_ok=True)
    img_path = "data/images/sample.jpg"

    # Create a small black image if it doesn't exist
    if not os.path.exists(img_path):
        img = Image.new('RGB', (32, 32), color='black')
        img.save(img_path)

    # Create COCO annotations file with one image and no annotations
    with open("data/annotations.json", "w") as f:
        json.dump({
            "images": [{"id": 1, "file_name": "sample.jpg", "width": 32, "height": 32}],
            "annotations": [],
            "categories": []
        }, f)

    os.makedirs("configs/benchmarks/p2", exist_ok=True)
    yaml_path = "configs/benchmarks/p2/bench-1.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump({
            "name": "Test Benchmark",
            "task": "detection",
            "dataset": {
                "kind": "coco_detection",
                "img_dir": "data/images", 
                "ann_file": "data/annotations.json"
            }
        }, f)

    # Create a dummy model file
    model_file = "models/dummy.onnx"
    os.makedirs("models", exist_ok=True)
    with open(model_file, "wb") as f:
        f.write(b"DUMMY ONNX MODEL")

    worker = EvalWorker(
        benchmark_yaml=yaml_path,
        auto_model={
            "format": "onnx",
            "path": model_file,
            "imgsz": 640
        },
        cancel_token=CancelToken()
    )

    result = {}

    def store_result(res):
        nonlocal result 
        result = res

    worker.signals.result.connect(store_result)
    worker.run()

    assert isinstance(result, dict), "Expected dict result"
    assert "metrics" in result, "Expected metrics in result"
    # Check for duration in various places
    has_duration = (
        "duration" in result.get("metrics", {}) or
        "duration" in result.get("meta", {}) or
        "runtime_sec" in result.get("artifacts", {})
    )
    assert has_duration, "Expected duration information in result (metrics, meta, or artifacts)"