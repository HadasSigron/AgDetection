# ag_detection_p3/runner.py
# ---------------------------------------------------------------
# FruitDetectionRunner: Evaluate a detection model on COCO in the background (QRunnable).
# Supports: SIMULATE (only if SIMULATE=1), YOLO(.pt), ONNX (optional stub).
# New: No more automatic fallback to SIMULATE; if the model is invalid — raise an error.
#      ONNX stub is allowed only if ALLOW_ONNX_STUB=1.
#      Real resume via ResultStore + saving/checking model/annotation signatures.
# ---------------------------------------------------------------

from __future__ import annotations

import os
import json
import time
from typing import Any, Dict, List

import logging

logger = logging.getLogger(__name__)

from PyQt6.QtCore import QObject, pyqtSignal, QRunnable

# Prevent ORT cloud provider attempts
os.environ.setdefault("ORT_DISABLE_AZURE", "1")

# Env flags
SIMULATE = os.environ.get("SIMULATE", "0") == "1"
ALLOW_ONNX_STUB = os.environ.get("ALLOW_ONNX_STUB", "0") == "1"

# Optional import
# try:
#     import onnxruntime as ort  # type: ignore
# except Exception:
#     ort = None
ort = None  # Will be lazily loaded inside _ensure_backend to avoid import crashes on Windows


try:
    from ultralytics import YOLO  # type: ignore
except Exception:
    YOLO = None

# COCO tools
from pycocotools.coco import COCO  # type: ignore
from pycocotools.cocoeval import COCOeval  # type: ignore

from .result_store import ResultStore


class WorkerSignals(QObject):
    progress = pyqtSignal(int)
    result = pyqtSignal(dict)
    finished = pyqtSignal()


class FruitDetectionRunner(QRunnable):
    """
    מריץ הערכה של מודל דיטקשן על דאטהסט COCO בת׳רד רקע.
    - model_path: קובץ מודל .pt (Ultralytics) או .onnx
    - dataset_path: תיקייה עם images/ ו- annotations.json
    - resume: אם True → מדלג על תמונות שכבר נשמרו להן חיזויים ב-ResultStore,
              בתנאי שהחותמות של מודל/אנוטציות תואמות (אחרת מאפס).
    """

    def __init__(self, model_path: str, dataset_path: str, resume: bool = False) -> None:
        super().__init__()
        self.model_path = model_path
        self.dataset_path = dataset_path
        self.resume = resume
        self._cancelled = False
        self.signals = WorkerSignals()

    def cancel(self) -> None:
        """Cooperative cancellation; the loop will stop after the current image."""
        self._cancelled = True

    def run(self) -> None:  # type: ignore[override]
        try:
            metrics = self._run_impl()
            self.signals.result.emit(metrics)
        except Exception as e:
            self.signals.result.emit({"error": f"{type(e).__name__}: {e}"})
        finally:
            self.signals.finished.emit()

    # ------------------- core impl -------------------

    def _run_impl(self) -> Dict[str, Any]:
        images_dir = os.path.join(self.dataset_path, "images")
        ann_path = os.path.join(self.dataset_path, "annotations.json")
        if not os.path.isdir(images_dir) or not os.path.isfile(ann_path):
            raise FileNotFoundError("Dataset not found (expect images/ and annotations.json)")

        coco_gt = COCO(ann_path)

        # Ensure a valid file_name for every image
        images = coco_gt.dataset.get("images", [])
        if not images:
            raise ValueError("No images in annotations.json")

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
            int(img["id"]): os.path.join(images_dir, img["file_name"])
            for img in images_norm
        }
        total = len(images_norm)

        store = ResultStore(self.dataset_path)
        store.open()
        try:
            # Resume / reset
            if not self.resume:
                store.clear()
            else:
                if not store.is_compatible(self.model_path, ann_path):
                    store.clear()

            # Update signatures
            store.set_meta(self.model_path, ann_path)

            already_done = store.get_completed_image_ids()
            done_count = len(already_done)

            # # Backend selection (and error policy)
            # mode, session, model, cls_to_cat = self._ensure_backend(coco_gt)


  # Backend selection (and error policy): do not throw outwards; return an error instead
            try:
                mode, session, model, cls_to_cat = self._ensure_backend(coco_gt)
            except Exception as e:
                return {
                    "error": f"Failed to load model: {type(e).__name__}: {e}",
                    "mode": None,
                    "ImagesTotal": len(coco_gt.dataset.get("images", [])),
                    "ImagesDone": 0,
                    "Cancelled": self._cancelled,
                }



            # Image loop (skip those already saved)
            for i, img in enumerate(images_norm, 1):
                if self._cancelled:
                    break

                image_id = int(img["id"])

                if image_id in already_done:
                    self._emit_progress(i, total)
                    continue

                preds_for_image: List[Dict[str, Any]] = []
                try:
                    if mode == "SIMULATE":
                        preds_for_image = self._infer_simulate_single(coco_gt, image_id)
                    elif mode == "ONNX":
                        path = imgid2path[image_id]
                        preds_for_image = self._infer_onnx_single(session, path, image_id)
                    elif mode == "YOLO(.pt)":
                        path = imgid2path[image_id]
                        preds_for_image = self._infer_yolo_single(model, path, image_id, cls_to_cat)
                    else:
                        raise RuntimeError(f"Unknown mode: {mode}")
                except Exception as e:
                    # Do not fail the whole run on a single image; continue, but print to console
                    logger.exception("[Runner] Inference failed on image id=%s", image_id)

                store.save_prediction(image_id, preds_for_image)
                done_count += 1
                self._emit_progress(i, total)

            # Evaluate all predictions (old + new)
            all_preds = store.load_all_predictions()
            metrics = self._coco_eval(coco_gt, all_preds, processed=done_count, mode=mode)
            return metrics

        finally:
            store.close()

    # ------------------- backend selection -------------------

    def _ensure_backend(self, coco_gt: COCO):
        """
        Determines which run path is chosen:
        - If SIMULATE=1 → simulation.
        - Otherwise by suffix: .pt (YOLO) / .onnx (ONNX).
        - No automatic fallback to SIMULATE on failure; raise a clear error.
        """
        if SIMULATE:
            return "SIMULATE", None, None, {}

        if not self.model_path or not os.path.isfile(self.model_path):
            raise FileNotFoundError("Model file not found")

        suffix = os.path.splitext(self.model_path)[1].lower()

        # ONNX
        if suffix == ".onnx":
            # if ort is None:
            #     raise RuntimeError("onnxruntime is not installed")
            global ort
            if ort is None:
                try:
                    import onnxruntime as ort  # type: ignore
                except Exception:
                    ort = None
            if ort is None:
                raise RuntimeError("onnxruntime is not installed")
            
            
            
            # ONNX stub – block by default to avoid “dummy runs” without awareness
            if not ALLOW_ONNX_STUB:
                raise NotImplementedError(
                    "ONNX post-processing is not implemented yet. "
                    "Set ALLOW_ONNX_STUB=1 to run a stub that returns no detections."
                )
            try:
                sess = ort.InferenceSession(self.model_path, providers=["CPUExecutionProvider"])
            except Exception as e:
                raise RuntimeError(f"Failed to load ONNX model: {e}")
            return "ONNX", sess, None, {}

        # YOLOv8 .pt
        if suffix == ".pt":
            if YOLO is None:
                raise RuntimeError("Ultralytics YOLO is not installed")
            try:
                model = YOLO(self.model_path)
            except Exception as e:
                raise RuntimeError(f"Failed to load YOLO(.pt) model: {e}")

            # Map YOLO classes to COCO categories
            model_names: Dict[int, str] = {int(k): v for k, v in model.names.items()}
            cls_to_cat = self._build_category_mapping(coco_gt, model_names)
            if not cls_to_cat:
                gt_cats = coco_gt.dataset.get("categories", [])
                if len(gt_cats) == 1:
                    only_id = int(gt_cats[0]["id"])
                    cls_to_cat = {k: only_id for k in model_names.keys()}
                else:
                    # If there is no mapping, it is better to stop with an error than to “drop” detections
                    raise RuntimeError(
                        "Could not map YOLO classes to COCO categories. "
                        "Use matching names or a single GT category."
                    )
            return "YOLO(.pt)", None, model, cls_to_cat

        raise ValueError(f"Unsupported model file extension: {suffix} (expected .pt or .onnx)")

    # ------------------- per-image inference helpers -------------------

    def _infer_simulate_single(self, coco_gt: COCO, image_id: int) -> List[Dict[str, Any]]:
        """Return GT as detections (score=0.99) – for simulation only."""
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
        ONNX stub: if ALLOW_ONNX_STUB=1 – return empty (metrics will be ~0).
        For a real implementation: preprocess -> session.run -> postprocess to normalize to COCO.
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
        """Map YOLO class indices to GT category_id (single class or by name)."""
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
            # Flexible matching (contains)
            for gt_name, gt_id in name_to_id.items():
                if gt_name in nm or nm in gt_name:
                    mapping[cls_idx] = gt_id
                    break
        return mapping

    # ------------------- evaluation -------------------

    def _coco_eval(self, coco_gt: COCO, predictions: List[Dict[str, Any]],
                   processed: int, mode: str) -> Dict[str, Any]:
        """Run COCOeval and return concise metrics for the UI."""
        tmp_path = None
        try:
            import tempfile
            tmp = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
            json.dump(predictions, tmp)
            tmp.close()
            tmp_path = tmp.name

            coco_dt = coco_gt.loadRes(tmp_path)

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
        """Emit progress 0..100; tiny sleep to keep the UI responsive."""
        pct = int((i / max(total, 1)) * 100)
        pct = max(0, min(100, pct))
        self.signals.progress.emit(pct)
        time.sleep(0.001)
