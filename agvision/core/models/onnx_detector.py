# core/models/onnx_detector.py
from __future__ import annotations
from typing import Dict, Any, List
import json
import logging

import numpy as np
import onnxruntime as ort
import cv2
import torch

log = logging.getLogger(__name__)

class OnnxYoloBatchDetector:
    """
    ONNX YOLOv8 detector with batch inference and COCO-ready postprocessing.
    Returns list of detections per image:
      [[x1, y1, x2, y2, score, coco_cat_id], ...]
    """

    def __init__(
        self,
        weights: str,
        dataset_class_map: Dict[int,int],
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int = 640,
        device: str | None = None,
        max_det: int = 100
    ):
        self.weights = str(weights)
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.max_det = max_det

        if dataset_class_map is None:
            raise ValueError("dataset_class_map must be provided (got None).")
        self.dataset_class_map = {int(k): int(v) for k, v in dataset_class_map.items()}

        providers = ["CPUExecutionProvider"]
        if device and str(device).lower() == "cuda":
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

        self.session = ort.InferenceSession(self.weights, providers=providers)
        self.input_name = self.session.get_inputs()[0].name

    # ---------------- preprocessing ----------------
    def _preprocess_image(self, path: str):
        img = cv2.imread(path)
        if img is None:
            raise FileNotFoundError(f"Image not found or cannot be read: {path}")
        img = img[:, :, ::-1]  # BGR -> RGB
        h0, w0 = img.shape[:2]
        r = float(self.imgsz) / max(h0, w0)
        new_size = (int(w0 * r), int(h0 * r))
        img_resized = cv2.resize(img, new_size, interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.float32)
        canvas[: new_size[1], : new_size[0], :] = img_resized.astype(np.float32) / 255.0
        img_tensor = np.transpose(canvas, (2, 0, 1))[None, ...]  # CHW + batch
        return img_tensor, r, w0, h0

    # ---------------- postprocessing ----------------
    def _postprocess(self, preds: np.ndarray, ratio: float, w0: int, h0: int) -> List[List[float]]:
        boxes, scores, classes = [], [], []
        preds = preds[0]  # remove batch dim

        if preds.ndim != 2 or preds.shape[1] < 6:
            log.debug("Unexpected ONNX output shape: %s", preds.shape)
            return []

        for det in preds:
            conf = float(det[4])
            class_scores = det[5:]
            cls_idx = int(np.argmax(class_scores))
            score = conf * float(class_scores[cls_idx])
            if score < self.conf:
                continue

            cx, cy, w, h = map(float, det[:4])
            x1 = max(0.0, (cx - w / 2.0) / ratio)
            y1 = max(0.0, (cy - h / 2.0) / ratio)
            x2 = min(w0, (cx + w / 2.0) / ratio)
            y2 = min(h0, (cy + h / 2.0) / ratio)

            coco_cat_id = self.dataset_class_map.get(cls_idx, cls_idx)
            boxes.append([x1, y1, x2, y2])
            scores.append(score)
            classes.append(coco_cat_id)

        if not boxes:
            return []

        boxes_tensor = torch.tensor(boxes, dtype=torch.float32)
        scores_tensor = torch.tensor(scores, dtype=torch.float32)
        keep = torch.ops.torchvision.nms(boxes_tensor, scores_tensor, self.iou)
        keep = keep[: self.max_det]

        out = []
        for i in keep:
            i = int(i.item())
            x1, y1, x2, y2 = boxes_tensor[i].tolist()
            score = float(scores_tensor[i].item())
            cls_id = classes[i]
            out.append([x1, y1, x2, y2, score, cls_id])
        return out

    # ---------------- batch inference ----------------
    def predict_batch(self, batch: List[str]) -> List[List[List[float]]]:
        results = []
        for path in batch:
            img_tensor, ratio, w0, h0 = self._preprocess_image(path)
            ort_outs = self.session.run(None, {self.input_name: img_tensor})
            detections = self._postprocess(ort_outs[0], ratio, w0, h0)
            results.append(detections)
        return results

# ---------------- helper to parse class_map robustly ----------------
def _parse_class_map(candidate: Any) -> Dict[int,int] | None:
    if candidate is None:
        return None
    if isinstance(candidate, dict):
        try:
            return {int(k): int(v) for k, v in candidate.items()}
        except Exception:
            return None
    if isinstance(candidate, str):
        s = candidate.strip()
        try:
            parsed = json.loads(s)
            if isinstance(parsed, dict):
                return {int(k): int(v) for k, v in parsed.items()}
        except Exception:
            pass
        try:
            import ast
            parsed = ast.literal_eval(s)
            if isinstance(parsed, dict):
                return {int(k): int(v) for k, v in parsed.items()}
        except Exception:
            pass
    return None

# ---------------- loader ----------------
def load_onnx_detector(cfg: Dict[str, Any]) -> OnnxYoloBatchDetector:
    candidate = cfg.get("class_map") or cfg.get("dataset", {}).get("class_map")
    parsed = _parse_class_map(candidate)
    if parsed is None:
        log.warning(
            "No valid class_map found. Falling back to identity mapping."
        )
        parsed = {i: i for i in range(1000)}

    detector = OnnxYoloBatchDetector(
        weights=cfg["model_path"],
        dataset_class_map=parsed,
        conf=float(cfg.get("conf_threshold", 0.25)),
        iou=float(cfg.get("iou_threshold", 0.45)),
        imgsz=int(cfg.get("imgsz", 640)),
        device=cfg.get("device"),
    )
    return detector
