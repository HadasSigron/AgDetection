# ag_detection_p3/runner.py
# ---------------------------------------------------------------
# FruitDetectionRunner: background evaluation (QRunnable) with COCO metrics.
# Supports: SIMULATE / YOLO(.pt) / ONNX-stub
# NEW: Real resume using ResultStore (skip images already processed) +
#      Auto-reset when model or annotations changed.
# ---------------------------------------------------------------

from __future__ import annotations

import os
import json
import time
from typing import Any, Dict, List

from PyQt6.QtCore import QObject, pyqtSignal, QRunnable

# Avoid optional Azure providers tries in ORT
os.environ.setdefault("ORT_DISABLE_AZURE", "1")

# Optional imports
try:
    import onnxruntime as ort  # type: ignore
except Exception:
    ort = None

try:
    from ultralytics import YOLO  # type: ignore
except Exception:
    YOLO = None

# COCO tools
from pycocotools.coco import COCO  # type: ignore
from pycocotools.cocoeval import COCOeval  # type: ignore

from .result_store import ResultStore

# SIMULATE mode for sanity
SIMULATE = os.environ.get("SIMULATE", "0") == "1"


class WorkerSignals(QObject):
    progress = pyqtSignal(int)
    result = pyqtSignal(dict)
    finished = pyqtSignal()


class FruitDetectionRunner(QRunnable):
    """
    Evaluate a fruit detection model on a COCO dataset in a background thread.
    - model_path: .onnx or .pt (Ultralytics) model file
    - dataset_path: folder containing 'images/' and 'annotations.json'
    - resume: if True → skip images that already have predictions saved in ResultStore,
              but only if model+annotations signatures match (auto-reset otherwise).
    """

    def __init__(self, model_path: str, dataset_path: str, resume: bool = False) -> None:
        super().__init__()
        self.model_path = model_path
        self.dataset_path = dataset_path
        self.resume = resume
        self._cancelled = False
        self.signals = WorkerSignals()

    def cancel(self) -> None:
        """Request cooperative cancellation; loop stops after the current image."""
        self._cancelled = True

    def run(self) -> None:  # type: ignore[override]
        try:
            metrics = self._run_impl()
            self.signals.result.emit(metrics)
        except Exception as e:
            self.signals.result.emit({"error": f"Runner crashed: {e!r}"})
        finally:
            self.signals.finished.emit()

    # ------------------- core impl -------------------

    def _run_impl(self) -> Dict[str, Any]:
        images_dir = os.path.join(self.dataset_path, "images")
        ann_path = os.path.join(self.dataset_path, "annotations.json")
        if not os.path.isdir(images_dir) or not os.path.isfile(ann_path):
            return {"error": "Dataset not found (expect images/ and annotations.json)"}

        coco_gt = COCO(ann_path)

        # Normalize images to ensure "file_name" exists
        images = coco_gt.dataset.get("images", [])
        if not images:
            return {"error": "No images in annotations.json"}

        images_norm: List[Dict[str, Any]] = []
        for img in images:
            fn = (
                img.get("file_name")
                or img.get("filename")
                or os.path.basename((img.get("path") or img.get("image_path") or "").strip())
            )
            if not fn:
                raise KeyError(f"Missing file_name/filename/path for image id={img.get('id')}")
            img2 = dict(img)
            img2["file_name"] = fn
            images_norm.append(img2)
        coco_gt.dataset["images"] = images_norm

        imgid2path: Dict[int, str] = {
            img["id"]: os.path.join(images_dir, img["file_name"])
            for img in images_norm
        }
        total = len(images_norm)

        # ---------- Result store & auto-reset ----------
        store = ResultStore(self.dataset_path)
        store.open()

        if not self.resume:
            # Fresh run → clear previous predictions to start clean
            store.clear()
        else:
            # Resume requested → auto-reset only if signatures don't match
            if not store.is_compatible(self.model_path, ann_path):
                store.clear()

        # Update metadata to reflect the current (model, annotations)
        store.set_meta(self.model_path, ann_path)

        already_done = store.get_completed_image_ids()
        done_count = len(already_done)

        # ---------- Choose inference path ----------
        mode = "SIMULATE"
        session = None
        model = None
        cls_to_cat: Dict[int, int] = {}

        if not SIMULATE:
            suffix = os.path.splitext(self.model_path)[1].lower()
            if suffix == ".onnx" and ort is not None:
                try:
                    session = ort.InferenceSession(self.model_path, providers=["CPUExecutionProvider"])
                    mode = "ONNX"
                except Exception:
                    session = None
            if session is None and suffix == ".pt" and YOLO is not None:
                try:
                    model = YOLO(self.model_path)
                    model_names: Dict[int, str] = {int(k): v for k, v in model.names.items()}
                    cls_to_cat = self._build_category_mapping(coco_gt, model_names)
                    if not cls_to_cat:
                        gt_cats = coco_gt.dataset.get("categories", [])
                        if len(gt_cats) == 1:
                            only_id = int(gt_cats[0]["id"])
                            cls_to_cat = {k: only_id for k in model_names.keys()}
                    mode = "YOLO(.pt)"
                except Exception:
                    model = None

        # ---------- Iterate images (skip already done on resume) ----------
        for i, img in enumerate(images_norm, 1):
            if self._cancelled:
                break

            image_id = img["id"]

            # Skip if we already have predictions saved for this image
            if image_id in already_done:
                self._emit_progress(i, total)
                continue

            preds_for_image: List[Dict[str, Any]] = []
            try:
                if mode == "SIMULATE":
                    preds_for_image = self._infer_simulate_single(coco_gt, image_id)
                elif mode == "ONNX" and session is not None:
                    path = imgid2path[image_id]
                    preds_for_image = self._infer_onnx_single(session, path, image_id)
                elif mode == "YOLO(.pt)" and model is not None:
                    path = imgid2path[image_id]
                    preds_for_image = self._infer_yolo_single(model, path, image_id, cls_to_cat)
                else:
                    preds_for_image = self._infer_simulate_single(coco_gt, image_id)
            except Exception as e:
                print(f"[Runner] Inference failed on image id={image_id}: {e!r}")

            # Persist predictions for this image (overwrites if existed)
            store.save_prediction(image_id, preds_for_image)
            done_count += 1
            self._emit_progress(i, total)

        # ---------- Evaluate using *all* saved predictions (old+new) ----------
        all_preds = store.load_all_predictions()
        metrics = self._coco_eval(coco_gt, all_preds, processed=done_count, mode=mode)

        store.close()
        return metrics

    # ------------------- per-image inference helpers -------------------

    def _infer_simulate_single(self, coco_gt: COCO, image_id: int) -> List[Dict[str, Any]]:
        """Return GT boxes as detections (score=0.99) for one image."""
        out: List[Dict[str, Any]] = []
        ann_ids = coco_gt.getAnnIds(imgIds=[image_id])
        for a in coco_gt.loadAnns(ann_ids):
            out.append({
                "image_id": image_id,
                "category_id": a["category_id"],
                "bbox": a["bbox"],
                "score": 0.99,
            })
        return out

    def _infer_onnx_single(self, session, image_path: str, image_id: int) -> List[Dict[str, Any]]:
        """
        ONNX single-image stub. Implement preprocess->session.run->postprocess to get real boxes.
        Currently returns an empty list so metrics will be near zero.
        """
        _ = session
        _ = image_path
        _ = image_id
        return []

    def _infer_yolo_single(self, model, image_path: str, image_id: int,
                           cls_to_cat: Dict[int, int]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        res = model(image_path, verbose=False)[0]
        if getattr(res, "boxes", None) is not None and len(res.boxes) > 0:
            boxes = res.boxes
            xyxy = boxes.xyxy.cpu().numpy()
            conf = boxes.conf.cpu().numpy() if getattr(boxes, "conf", None) is not None else [0.0] * len(xyxy)
            cls  = boxes.cls.cpu().numpy()  if getattr(boxes, "cls",  None) is not None else [0]   * len(xyxy)

            for j in range(len(xyxy)):
                x1, y1, x2, y2 = map(float, xyxy[j])
                w = max(0.0, x2 - x1)
                h = max(0.0, y2 - y1)
                score = float(conf[j])
                cls_idx = int(cls[j])
                if cls_idx not in cls_to_cat:
                    continue
                out.append({
                    "image_id": image_id,
                    "category_id": int(cls_to_cat[cls_idx]),
                    "bbox": [x1, y1, w, h],
                    "score": score,
                })
        return out

    # ------------------- mapping helpers -------------------

    def _build_category_mapping(self, coco_gt: COCO, model_class_names: Dict[int, str]) -> Dict[int, int]:
        """Map model class indices to GT category_ids (single-class or by name)."""
        gt_cats = coco_gt.dataset.get("categories", [])
        if not gt_cats:
            return {}
        if len(gt_cats) == 1:
            only_id = int(gt_cats[0]["id"])
            return {k: only_id for k in model_class_names.keys()}

        name_to_id = {str(c["name"]).strip().lower(): int(c["id"]) for c in gt_cats}
        mapping: Dict[int, int] = {}
        for cls_idx, cls_name in model_class_names.items():
            nm = str(cls_name).strip().lower()
            if nm in name_to_id:
                mapping[cls_idx] = name_to_id[nm]
                continue
            for gt_name, gt_id in name_to_id.items():
                if gt_name in nm or nm in gt_name:
                    mapping[cls_idx] = gt_id
                    break
        return mapping

    # ------------------- evaluation -------------------

    def _coco_eval(self, coco_gt: COCO, predictions: List[Dict[str, Any]],
                   processed: int, mode: str) -> Dict[str, Any]:
        """Run COCOeval and return compact metrics for the UI."""
        tmp_path = None
        try:
            import tempfile
            tmp = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
            json.dump(predictions, tmp)
            tmp.close()
            tmp_path = tmp.name

            coco_dt = coco_gt.loadRes(tmp_path) if predictions else coco_gt.loadRes([])

            evaluator = COCOeval(coco_gt, coco_dt, iouType="bbox")
            evaluator.evaluate()
            evaluator.accumulate()
            evaluator.summarize()

            stats = evaluator.stats
            return {
                "mAP_0.5:0.95": float(stats[0]),
                "mAP_0.5":      float(stats[1]),
                "mAP_0.75":     float(stats[2]),
                "AR@1":         float(stats[6]),
                "AR@10":        float(stats[7]),
                "AR@100":       float(stats[8]),
                "ImagesTotal":  len(coco_gt.dataset.get("images", [])),
                "ImagesDone":   processed,
                "Cancelled":    self._cancelled,
                "mode":         mode,
            }
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except Exception:
                    pass

    # ------------------- utils -------------------

    def _emit_progress(self, i: int, total: int) -> None:
        """Emit integer progress 0..100; tiny sleep to keep UI responsive but not spammy."""
        pct = int((i / max(total, 1)) * 100)
        self.signals.progress.emit(pct)
        time.sleep(0.001)
