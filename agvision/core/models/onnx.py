from __future__ import annotations
from pathlib import Path
from typing import List, Dict, Any, Optional
import numpy as np
import onnxruntime as ort
import cv2

class OnnxYoloBatchDetector:
    """
    ONNX YOLOv8 detector with batch inference.
    Returns detections per image in COCO-ready format:
      [[x1, y1, x2, y2, score, cls_id], ...]
    """

    def __init__(
        self,
        weights: str,
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int = 640,
        device: Optional[str] = None
    ):
        self.weights = str(weights)
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz

        providers = ["CPUExecutionProvider"]
        if device and device.lower() == "cuda":
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

        self.session = ort.InferenceSession(self.weights, providers=providers)
        self.input_name = self.session.get_inputs()[0].name

    def _preprocess_image(self, path: str) -> np.ndarray:
        img = cv2.imread(path)[:, :, ::-1]  # BGR -> RGB
        h0, w0 = img.shape[:2]
        r = self.imgsz / max(h0, w0)
        new_size = (int(w0*r), int(h0*r))
        img_resized = cv2.resize(img, new_size, interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        canvas[:new_size[1], :new_size[0], :] = img_resized
        img_tensor = canvas.astype(np.float32) / 255.0
        img_tensor = np.transpose(img_tensor, (2, 0, 1))  # HWC -> CHW
        return img_tensor, r, w0, h0

    def predict_batch(self, batch_samples: List[Dict[str, Any]]) -> List[List[List[float]]]:
        """
        batch_samples: [{"id": int, "path": str}, ...]
        Returns per-image detections: [[x1,y1,x2,y2,score,cls_id], ...]
        """
        # Preprocess all images
        imgs, ratios, orig_sizes = [], [], []
        for sample in batch_samples:
            path = sample["path"]
            img_tensor, r, w0, h0 = self._preprocess_image(path)
            imgs.append(img_tensor)
            ratios.append(r)
            orig_sizes.append((w0, h0))

        # Stack to (N,3,H,W)
        batch_input = np.vstack(imgs)

        # Run inference
        ort_outs = self.session.run(None, {self.input_name: batch_input})

        results: List[List[List[float]]] = []
        for i, pred in enumerate(ort_outs[0]):
            dets = self._postprocess(pred[np.newaxis, :, :], ratios[i], orig_sizes[i][0], orig_sizes[i][1])
            results.append(dets)

        return results

    def _postprocess(self, preds: np.ndarray, ratio: float, w0: int, h0: int) -> List[List[float]]:
        """
        preds shape: (1, N, 85)  -> [x, y, w, h, conf, cls0, cls1, ...]
        """
        preds = preds[0]  # remove batch dim
        boxes: List[List[float]] = []
        for det in preds:
            conf = det[4]
            cls_id = int(np.argmax(det[5:]))
            score = conf * det[5+cls_id]
            if score < self.conf:
                continue
            cx, cy, w, h = det[:4]
            # convert from xywh to xyxy
            x1 = max(0.0, (cx - w/2)/ratio)
            y1 = max(0.0, (cy - h/2)/ratio)
            x2 = min(w0, (cx + w/2)/ratio)
            y2 = min(h0, (cy + h/2)/ratio)
            boxes.append([x1, y1, x2, y2, float(score), cls_id])
        return boxes
