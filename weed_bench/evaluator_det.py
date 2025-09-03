import os
from pathlib import Path
import glob
import json
import cv2
import torch
from typing import Dict, List
from ultralytics import YOLO
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from .io import (
    read_split_csv,
    yolo_label_path,
    read_yolo_boxes_pixels,
    ensure_run_dir,
)


class DetectionEvaluator:
    """
    Evaluate a YOLO detection model on a CSV split.
    - Runs inference in batches (Ultralytics handles I/O/NMS internally).
    - Updates TorchMetrics MeanAveragePrecision (COCO-style mAP 0.5:0.95).
    - Writes per-image intermediate results to JSONL for partial results.
    - Supports cooperative stop via a cancel_token checked each batch.
    """

    def __init__(
        self,
        model_path: str,
        csv_path: str,
        images_dir: str,
        labels_dir: str,
        batch_size: int = 8,
    ):
        self.model_path = model_path
        self.csv_path = csv_path
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.batch = batch_size

        # Build image path list (prefer absolute or join with images_dir by basename)
        rel_paths = read_split_csv(csv_path)
        self.images = [
            p if os.path.isabs(p) else os.path.join(images_dir, os.path.basename(p))
            for p in rel_paths
        ]
        self.total = len(self.images)

        # --- resume snippet: skip images already processed in previous runs ---
        processed = set()
        # assume runs/ is project runs folder (adjust if your runs folder is elsewhere)
        # using project root relative to this file makes it more robust than os.getcwd()
        project_root = Path(__file__).resolve().parents[1]
        runs_root = project_root / "runs"
        pattern = str(runs_root / "*" / "results.jsonl")

        for fp in glob.glob(pattern):
            try:
                with open(fp, "r", encoding="utf-8") as fh:
                    for line in fh:
                        try:
                            r = json.loads(line)
                            img = r.get("image", "")
                            if img:
                                # store basename for compatibility with how self.images are built
                                processed.add(os.path.basename(img))
                        except Exception:
                            continue
            except Exception:
                continue

        if processed:
            # filter to keep only images that were not processed yet
            self.images = [p for p in self.images if os.path.basename(p) not in processed]
            self.total = len(self.images)
        # --- end resume snippet ---

        # Load YOLO model (inference-only)
        self.model = YOLO(model_path)

        # TorchMetrics mAP (bbox)
        self.metric = MeanAveragePrecision(iou_type="bbox")

        # Run directory + JSONL for partials
        self.run_dir = ensure_run_dir()
        self.jsonl_path = os.path.join(self.run_dir, "results.jsonl")
        self._jsonl = open(self.jsonl_path, "a", encoding="utf-8")

        self._processed = 0

    def _chunk(self, seq: List[str], n: int):
        for i in range(0, len(seq), n):
            yield seq[i : i + n]

    def num_batches(self) -> int:
        from math import ceil

        return (self.total + self.batch - 1) // self.batch

    def run_batches(self, cancel_token: Dict[str, bool]):
        """
        Yield a progress dict after each batch:
            {"processed": int, "total": int, "run_dir": str}
        """
        for paths in self._chunk(self.images, self.batch):
            if cancel_token.get("stop"):
                break

            # Ultralytics returns a list of Results, one per image
            results = self.model.predict(source=paths, verbose=False)

            preds_for_metric, gts_for_metric = [], []

            for pth, res in zip(paths, results):
                # Read GT
                img = cv2.imread(pth)
                if img is None:
                    # Skip missing images
                    continue
                h, w = img.shape[:2]
                gt_boxes_np, gt_labels_np = read_yolo_boxes_pixels(
                    yolo_label_path(pth, self.labels_dir), w, h
                )

                # Convert preds to TorchMetrics format
                b = res.boxes  # Boxes object
                # Ensure shapes are correct (N, 4), (N,), (N,)
                boxes = b.xyxy
                scores = b.conf
                labels = b.cls

                if boxes is None:
                    boxes = torch.empty((0, 4))
                    scores = torch.empty((0,))
                    labels = torch.empty((0,), dtype=torch.long)
                else:
                    boxes = boxes.detach().cpu()
                    scores = scores.detach().view(-1).cpu()
                    labels = labels.detach().view(-1).to(torch.long).cpu()

                pred = {"boxes": boxes, "scores": scores, "labels": labels}
                gt = {
                    "boxes": torch.as_tensor(gt_boxes_np, dtype=torch.float32),
                    "labels": torch.as_tensor(gt_labels_np, dtype=torch.long),
                }

                preds_for_metric.append(pred)
                gts_for_metric.append(gt)

                # Write one JSONL row per image
                row = {
                    "image": pth,
                    "pred": {
                        "boxes": boxes.tolist(),
                        "scores": scores.tolist(),
                        "labels": labels.tolist(),
                    },
                    "gt": {
                        "boxes": gt_boxes_np.tolist(),
                        "labels": gt_labels_np.tolist(),
                    },
                }
                self._jsonl.write(json.dumps(row) + "\n")

            # Update metrics for this batch
            if preds_for_metric and gts_for_metric:
                self.metric.update(preds_for_metric, gts_for_metric)

            self._processed += len(paths)
            yield {"processed": self._processed, "total": self.total, "run_dir": self.run_dir}

    def summarize(self):
        """Compute final/partial metrics and convert tensors to Python types safely."""
        out = self.metric.compute()
        self._jsonl.close()

        def to_py(x):

            # 1) handle torch.Tensor-like (detach/cpu/numpy)
            try:
                import torch
                torch_tensor_type = getattr(torch, "Tensor", None)
            except Exception:
                torch_tensor_type = None

            # torch Tensor: convert using detach/cpu/numpy
            if torch_tensor_type is not None and isinstance(x, torch_tensor_type):
                try:
                    arr = x.detach().cpu().numpy()
                    return to_py(arr)
                except Exception:
                    # fallthrough to other handlers
                    pass

            # 2) objects exposing .detach().cpu().numpy() pattern (torch-like)
            # e.g., custom wrapper that defines detach()/cpu()/numpy()
            if hasattr(x, "detach") and callable(getattr(x, "detach")):
                try:
                    arr = x.detach().cpu().numpy()
                    return to_py(arr)
                except Exception:
                    pass

            # 3) objects exposing .numpy() (numpy-like)
            if hasattr(x, "numpy") and callable(getattr(x, "numpy")):
                try:
                    arr = x.numpy()
                    return to_py(arr)
                except Exception:
                    pass

            # 4) numpy scalar (np.generic) -> native python number
            try:
                import numpy as _np
                if isinstance(x, _np.generic):
                    # e.g., np.float64, np.int32
                    # use item() to get native python scalar
                    try:
                        return x.item()
                    except Exception:
                        return float(x)
                # numpy array -> list (recursively convert elements)
                if isinstance(x, _np.ndarray):
                    # convert to nested python lists, then convert elements
                    lst = x.tolist()
                    return to_py(lst)
            except Exception:
                # numpy might not be available; ignore and continue
                pass

            # 5) dict/list/tuple: recurse
            if isinstance(x, dict):
                return {k: to_py(v) for k, v in x.items()}
            if isinstance(x, (list, tuple)):
                return [to_py(v) for v in x]

            # 6) fallback: plain python numeric types or others unchanged
            return x

        if isinstance(out, dict):
            return {k: to_py(v) for k, v in out.items()}
        else:
            # metric.compute() might return a scalar or other type; handle gracefully
            return to_py(out)