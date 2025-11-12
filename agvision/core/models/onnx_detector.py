from __future__ import annotations
from typing import Dict, Any, List, Optional, Tuple
import json
import logging
import numpy as np
import onnxruntime as ort
import cv2
import torch
import ast  # for robust parsing of class_map string

log = logging.getLogger(__name__)


def _nms_pure_python(boxes: torch.Tensor, scores: torch.Tensor, iou_thr: float) -> torch.Tensor:
    """Fallback NMS implementation in pure Python (slow but safe)."""
    b = boxes.numpy()
    s = scores.numpy()
    x1, y1, x2, y2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = s.argsort()[::-1]
    keep: List[int] = []

    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)

        inds = np.where(ovr <= iou_thr)[0]
        order = order[inds + 1]

    return torch.tensor(keep, dtype=torch.long)


def _nms_torchvision(boxes: torch.Tensor, scores: torch.Tensor, iou_thr: float) -> torch.Tensor:
    """Try torchvision NMS; fallback to pure-Python NMS if unavailable."""
    try:
        from torchvision.ops import nms as tv_nms  # type: ignore
        return tv_nms(boxes, scores, float(iou_thr))
    except Exception:
        try:
            return torch.ops.torchvision.nms(boxes, scores, float(iou_thr))  # type: ignore[attr-defined]
        except Exception:
            return _nms_pure_python(boxes, scores, iou_thr)


def _select_onnx_output(ort_outs: List[np.ndarray]) -> Tuple[np.ndarray, str]:
    """
    Detect ONNX output format:
      - "nms6": (N,6) => [x1,y1,x2,y2,score,cls]  (NMS baked-in)
      - "raw":  (N, >6) with coords+scores (e.g., [cx,cy,w,h,obj,cls...])
    Return (array_2d, kind).
    """
    arrays = [o for o in ort_outs if isinstance(o, np.ndarray)]
    if not arrays:
        raise RuntimeError("ONNX session returned no ndarray outputs.")

    def two_d(a: np.ndarray) -> np.ndarray:
        if a.ndim == 3 and a.shape[0] == 1:
            a = a[0]
        if a.ndim == 2 and a.shape[1] < 6 and a.shape[0] >= 6:
            a = a.transpose(1, 0)
        return a

    candidates = []
    for arr in arrays:
        aa = two_d(arr)
        if isinstance(aa, np.ndarray) and aa.ndim == 2:
            candidates.append(aa)

    for a in candidates:
        if a.shape[1] == 6:
            return a, "nms6"

    for a in candidates:
        if a.shape[1] > 6:
            return a, "raw"

    # As a last resort, pick the first 2D and guess
    if candidates:
        kind = "nms6" if candidates[0].shape[1] == 6 else "raw"
        return candidates[0], kind

    raise RuntimeError("Could not detect ONNX output format (expected (N,6) or (N,>6)).")


class OnnxYoloBatchDetector:
    """
    ONNX YOLO detector (YOLOv8/YOLO11) with:
      - Center-letterbox preprocessing (dw, dh, r)
      - Auto-detect output: NMS baked-in vs. raw
      - Proper score logic for raw (obj * max(cls))
      - NMS with robust fallbacks
      - Outputs absolute pixel coords in ORIGINAL image space: [x1,y1,x2,y2,score,cls]
    """

    def __init__(
        self,
        weights: str,
        dataset_class_map: Optional[Dict[int, int]],
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int = 640,
        device: Optional[str] = None,
        max_det: int = 300,
    ):
        if not dataset_class_map:
            log.warning("No valid class_map provided. Using identity mapping for first 1000 classes.")
            dataset_class_map = {i: i for i in range(1000)}

        self.dataset_class_map = {int(k): int(v) for k, v in dataset_class_map.items()}
        self.weights = str(weights)
        self.conf = float(conf)
        self.iou = float(iou)
        self.imgsz = int(imgsz)
        self.max_det = int(max_det)

        providers = ["CPUExecutionProvider"]
        if device and str(device).lower().startswith("cuda"):
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

        self.session = ort.InferenceSession(self.weights, providers=providers)
        self.input_name = self.session.get_inputs()[0].name

    # ---------------- preprocessing (center letterbox) ----------------
    def _preprocess_image(self, path: str) -> Tuple[np.ndarray, float, float, float, int, int]:
        """
        Resize with aspect ratio using center letterbox.
        Returns:
          x: (1,3,H,W) float32 in [0,1]
          r: scale ratio
          dw, dh: paddings (left/top)
          w0, h0: original size
        """
        img = cv2.imread(path)
        if img is None:
            raise FileNotFoundError(f"Image not found or cannot be read: {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h0, w0 = img.shape[:2]

        r = min(self.imgsz / w0, self.imgsz / h0)
        new_w, new_h = int(round(w0 * r)), int(round(h0 * r))
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        canvas = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.float32)
        dw = (self.imgsz - new_w) // 2
        dh = (self.imgsz - new_h) // 2
        canvas[dh:dh + new_h, dw:dw + new_w, :] = resized.astype(np.float32) / 255.0

        x = np.transpose(canvas, (2, 0, 1))[None, ...].astype(np.float32)  # (1,3,H,W)
        return x, float(r), float(dw), float(dh), w0, h0

    # ---------------- postprocessing ----------------
    def _postprocess(
        self,
        preds: np.ndarray,
        kind: str,
        r: float,
        dw: float,
        dh: float,
        w0: int,
        h0: int,
    ) -> List[List[float]]:
        """
        Return list of [x1,y1,x2,y2,score,cat] in ORIGINAL pixels.
        kind:
          - "nms6": preds -> [x1,y1,x2,y2,score,cls]
          - "raw" : preds -> [cx,cy,w,h,obj,cls...]
        """
        out: List[List[float]] = []

        if kind == "nms6":
            for x1i, y1i, x2i, y2i, score, cls_idx in preds:
                score = float(score)
                if score < self.conf:
                    continue
                # Undo center-letterbox
                x1 = max(0.0, (float(x1i) - dw) / r)
                y1 = max(0.0, (float(y1i) - dh) / r)
                x2 = min(float(w0), (float(x2i) - dw) / r)
                y2 = min(float(h0), (float(y2i) - dh) / r)
                if x2 <= x1 or y2 <= y1:
                    continue
                cls_ds = int(self.dataset_class_map.get(int(cls_idx), int(cls_idx)))
                out.append([x1, y1, x2, y2, score, float(cls_ds)])
            return out[: self.max_det]

        # kind == "raw"
        if preds.ndim != 2 or preds.shape[1] < 6:
            log.warning("Unexpected raw ONNX output shape: %s", preds.shape)
            return []

        num_coords = 4  # cx, cy, w, h
        boxes: List[List[float]] = []
        scores: List[float] = []
        classes: List[int] = []

        for det in preds:
            cx, cy, w, h = det[0], det[1], det[2], det[3]
            obj = float(det[4]) if det.shape[0] >= 5 else 1.0
            cls_scores = det[5:] if det.shape[0] > 5 else np.array([1.0], dtype=np.float32)

            cls_idx_model = int(np.argmax(cls_scores))
            score = obj * float(cls_scores[cls_idx_model])

            if score < self.conf:
                continue

            raw = np.array([cx, cy, w, h], dtype=float)
            if raw.max() <= 1.5:  # normalized 0..1
                cx, cy, w, h = (raw * self.imgsz).tolist()
            else:
                cx, cy, w, h = raw.tolist()

            # Convert cxcywh (in canvas) -> xyxy, then undo center-letterbox
            x1i = cx - w / 2.0
            y1i = cy - h / 2.0
            x2i = cx + w / 2.0
            y2i = cy + h / 2.0
            x1 = max(0.0, (x1i - dw) / r)
            y1 = max(0.0, (y1i - dh) / r)
            x2 = min(float(w0), (x2i - dw) / r)
            y2 = min(float(h0), (y2i - dh) / r)
            if x2 <= x1 or y2 <= y1:
                continue

            coco_cat_id = int(self.dataset_class_map.get(int(cls_idx_model), int(cls_idx_model)))
            boxes.append([x1, y1, x2, y2])
            scores.append(float(score))
            classes.append(coco_cat_id)

        if not boxes:
            return []

        b = torch.tensor(boxes, dtype=torch.float32)
        s = torch.tensor(scores, dtype=torch.float32)
        keep = _nms_torchvision(b, s, self.iou)[: self.max_det]

        for i in keep.tolist():
            x1, y1, x2, y2 = b[i].tolist()
            out.append([x1, y1, x2, y2, float(s[i].item()), float(classes[i])])

        return out

    # ---------------- batch inference ----------------
    def predict_batch(self, batch: List[str]) -> List[List[List[float]]]:
        """
        Input: list of image paths.
        Output: per-image detections [[x1,y1,x2,y2,score,cat], ...] in original pixels.
        """
        results: List[List[List[float]]] = []
        for path in batch:
            try:
                x, r, dw, dh, w0, h0 = self._preprocess_image(path)
                ort_outs = self.session.run(None, {self.input_name: x})
                preds, kind = _select_onnx_output(ort_outs)
                detections = self._postprocess(preds, kind, r, dw, dh, w0, h0)
                results.append(detections)
            except FileNotFoundError as e:
                log.error("Failed to process image %s: %s", path, e)
                results.append([])
            except Exception as e:
                log.error("Error during prediction for %s: %s", path, e)
                results.append([])
        return results


# ---------------- convenience loader ----------------
def _parse_class_map(candidate: Any) -> Optional[Dict[int, int]]:
    """Parse class_map from dict/JSON-string/Python-dict-string; returns model->dataset map."""
    if candidate is None:
        return None
    if isinstance(candidate, dict):
        try:
            return {int(k): int(v) for k, v in candidate.items()}
        except Exception:
            return None
    if isinstance(candidate, str):
        # Try JSON first
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return {int(k): int(v) for k, v in parsed.items()}
        except Exception:
            pass
        # Try Python literal dict
        try:
            parsed = ast.literal_eval(candidate)
            if isinstance(parsed, dict):
                return {int(k): int(v) for k, v in parsed.items()}
        except Exception:
            return None
    return None


def load_onnx_detector(cfg: Dict[str, Any]) -> OnnxYoloBatchDetector:
    """
    Build detector from a generic config dict.
    Looks for class_map in: cfg['model']['class_map'] -> cfg['class_map'] -> cfg['dataset']['class_map'].
    """
    candidate = (
        cfg.get("model", {}).get("class_map")
        or cfg.get("class_map")
        or cfg.get("dataset", {}).get("class_map")
    )
    parsed = _parse_class_map(candidate)

    model_cfg = cfg.get("model", {})
    conf = float(model_cfg.get("conf_threshold", cfg.get("conf_threshold", 0.25)) or 0.25)

    return OnnxYoloBatchDetector(
        weights=model_cfg.get("weights", cfg.get("model_path", "")),
        dataset_class_map=parsed,
        conf=conf,
        iou=float(model_cfg.get("iou_threshold", 0.45) or 0.45),
        imgsz=int(model_cfg.get("imgsz", 640) or 640),
        device=model_cfg.get("device"),
        max_det=int(model_cfg.get("max_det", 300) or 300),
    )
