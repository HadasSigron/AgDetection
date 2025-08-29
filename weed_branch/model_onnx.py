from __future__ import annotations
from typing import Tuple, List
import numpy as np
import onnxruntime as ort
import cv2


class ONNXSegModel:
    """
    Runs an exported YOLOv8-seg ONNX model and returns a binary mask using simple post-processing:
    - Decodes the two outputs: det(1,116,N) and proto(1,32,128,128)
    - Selects detections above conf threshold, composes masks from proto+coeffs, merges them.
    *Simplification*: no full NMS, just union of all eligible masks. Sufficient for sprint/demo.
    """

    def __init__(self, onnx_path: str, providers: List[str] | None = None) -> None:
        so = ort.SessionOptions()
        so.log_severity_level = 3
        providers = providers or (["CPUExecutionProvider"])
        self.sess = ort.InferenceSession(onnx_path, sess_options=so, providers=providers)
        self.input_name = self.sess.get_inputs()[0].name
        self.stride_mask = None  # Will be filled after first run

    @staticmethod
    def _letterbox(img: np.ndarray, new_shape=(512, 512), color=(114, 114, 114)) -> Tuple[np.ndarray, float, Tuple[int, int]]:
        """Resize+pad to preserve aspect ratio, like YOLO. Returns img, scale, pad."""
        shape = img.shape[:2]  # (h,w)
        r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
        new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))
        dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
        dw, dh = dw // 2, dh // 2
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
        img = cv2.copyMakeBorder(img, dh, dh, dw, dw, cv2.BORDER_CONSTANT, value=color)
        return img, r, (dw, dh)

    def _preprocess(self, img: np.ndarray, input_size: Tuple[int, int]) -> Tuple[np.ndarray, float, Tuple[int, int]]:
        """RGB uint8 -> 1x3xHxW float32 [0,1], with letterbox."""
        im, scale, pad = self._letterbox(img, new_shape=input_size)
        im = im.astype(np.float32) / 255.0
        im = np.transpose(im, (2, 0, 1))[None, ...]  # (1,3,H,W)
        return im, scale, pad

    @staticmethod
    def _sigmoid(x):
        return 1 / (1 + np.exp(-x))

    def infer_mask_union(self, img_rgb: np.ndarray, input_size=(512, 512), conf_th=0.25, top_k=20) -> np.ndarray:
        """
        Returns a binary mask in the original image size (True = object).
        """
        h0, w0 = img_rgb.shape[:2]
        blob, scale, (dw, dh) = self._preprocess(img_rgb, input_size)

        det, proto = self.sess.run(None, {self.input_name: blob})
        # det: (1, C, N)  where C = 116 = 4 + 80 + 32   (YOLOv8-seg COCO)
        det = np.squeeze(det, 0)               # (C, N)
        det = det.transpose(1, 0)              # (N, C)
        proto = np.squeeze(proto, 0)           # (32, 128, 128)

        boxes = det[:, :4]
        cls_scores = det[:, 4:84]              # 80 classes
        coeffs = det[:, 84:]                   # 32 mask coeffs

        obj_conf = np.max(cls_scores, axis=1)  # max over classes
        keep = obj_conf >= conf_th
        if not np.any(keep):
            return np.zeros((h0, w0), dtype=bool)

        # Select up to top_k
        idxs = np.argsort(-obj_conf[keep])[:top_k]
        sel_boxes = boxes[keep][idxs]
        sel_coeffs = coeffs[keep][idxs]

        # Compose masks from proto and coeffs
        proto = proto.reshape(32, -1)                          # (32, 16384)
        masks = self._sigmoid(np.matmul(sel_coeffs, proto))    # (K, 16384)
        masks = masks.reshape(-1, 128, 128)

        # Upscale to input size (after letterbox)
        masks_up = np.stack([cv2.resize(m, input_size, interpolation=cv2.INTER_LINEAR) for m in masks], axis=0)

        # Optional crop by bounding boxes (helps reduce noise)
        # Convert YOLO box (cx,cy,w,h) back to letterboxed input space
        final = np.zeros(input_size, dtype=np.float32)
        for k, m in enumerate(masks_up):
            cx, cy, bw, bh = sel_boxes[k]
            x1 = int(max(cx - bw / 2, 0))
            y1 = int(max(cy - bh / 2, 0))
            x2 = int(min(cx + bw / 2, input_size[1] - 1))
            y2 = int(min(cy + bh / 2, input_size[0] - 1))
            crop = np.zeros_like(m)
            crop[y1:y2, x1:x2] = m[y1:y2, x1:x2]
            final = np.maximum(final, crop)

        # Remove padding and resize back to original size
        pad_x, pad_y = dw, dh
        inner = final[pad_y: input_size[0]-pad_y, pad_x: input_size[1]-pad_x]
        if inner.size == 0:
            inner = final
        pred_full = cv2.resize(inner, (w0, h0), interpolation=cv2.INTER_LINEAR)

        # Return as binary
        return (pred_full >= 0.5)
