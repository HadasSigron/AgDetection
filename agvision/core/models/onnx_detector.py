from __future__ import annotations
from typing import Dict, Any, List, Optional
import json
import logging
import numpy as np
import onnxruntime as ort
import cv2
import torch
import ast # Required for robust parsing of class_map string

log = logging.getLogger(__name__)

class OnnxYoloBatchDetector:
    """ONNX YOLOv8 detector with batch inference and COCO-ready postprocessing."""

    def __init__(
        self,
        weights: str,
        dataset_class_map: Dict[int,int],
        conf: float = 0.001,
        iou: float = 0.45,
        imgsz: int = 640,
        device: str | None = None,
        max_det: int = 100
    ):
        if dataset_class_map is None:
            raise ValueError("dataset_class_map must be provided (got None).")
        # Ensure keys/values are integers
        self.dataset_class_map = {int(k): int(v) for k, v in dataset_class_map.items()}
        self.weights = str(weights)
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.max_det = max_det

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
        new_size = (int(w0*r), int(h0*r))
        img_resized = cv2.resize(img, new_size, interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.float32)
        canvas[:new_size[1], :new_size[0], :] = img_resized.astype(np.float32) / 255.0
        img_tensor = np.transpose(canvas, (2,0,1))[None, ...]  # CHW + batch
        return img_tensor, r, w0, h0

    # ---------------- postprocessing ----------------
    def _postprocess(self, preds: np.ndarray, ratio: float, w0: int, h0: int) -> List[List[float]]:
        # YOLOv8 ONNX raw output is typically (1, N_features, N_boxes) 
        # or (1, N_boxes, N_features). We need (N_boxes, N_features).
        
        if preds.ndim == 3:
            preds = preds[0]
            
        num_coords = 4  # cx, cy, w, h
        
        # Transpose if the shape is (N_features, N_boxes) -> (N_boxes, N_features)
        # N_features for YOLOv8 is typically 4 + N_classes (e.g., 4 + 80 = 84)
        if preds.shape[0] < 6 and preds.shape[1] > preds.shape[0]:
            preds = preds.transpose(1, 0)
            
        if preds.shape[1] < 6:
            log.warning("Unexpected ONNX output shape: %s", preds.shape)
            return []

        boxes, scores, classes = [], [], []
        
        for det in preds:
            # --- FIX: YOLOv8 Scoring Logic ---
            # YOLOv8 ONNX output: [cx, cy, w, h, score_cls_0, score_cls_1, ...]
            # The class scores already include the objectness confidence.
            all_class_scores = det[num_coords:] 
            cls_idx_model = int(np.argmax(all_class_scores)) 
            score = float(all_class_scores[cls_idx_model])

            # 1. Confidence Threshold
            if score < self.conf:
                continue
            
            # 2. Class Mapping/Garbage Filtering (Prevents 6314 error)
            # Only proceed if the detected class index is mapped.
            if cls_idx_model not in self.dataset_class_map:
                continue
            
            # 3. BBox Scaling (CRITICAL FIX for zero metrics)
            # The raw coordinates are often normalized (0-1). We must scale them 
            # to the input image size (self.imgsz, typically 640) space first.
            raw_coords = det[:num_coords]
            
            # Assuming 0-1 normalized coordinates: Scale to 640x640 space
            bbox_scaled_to_imgsz = raw_coords * self.imgsz 
            cx, cy, w, h = map(float, bbox_scaled_to_imgsz)

            # 4. Un-Letterbox (Scaling back to original image size: w0, h0)
            # ratio = scaling factor from original image to 640x640 space
            x1 = max(0.0, (cx - w/2.0)/ratio)
            y1 = max(0.0, (cy - h/2.0)/ratio)
            x2 = min(w0, (cx + w/2.0)/ratio)
            y2 = min(h0, (cy + h/2.0)/ratio)
            
            # Sanity check for valid box
            if x2 <= x1 or y2 <= y1:
                continue
            
            # 5. Final Class Mapping
            coco_cat_id = self.dataset_class_map[cls_idx_model]
            
            boxes.append([x1, y1, x2, y2])
            scores.append(score)
            classes.append(coco_cat_id)

        if not boxes:
            return []

        boxes_tensor = torch.tensor(boxes, dtype=torch.float32)
        scores_tensor = torch.tensor(scores, dtype=torch.float32)
        
        # Apply NMS (Non-Maximum Suppression)
        keep = torch.ops.torchvision.nms(boxes_tensor, scores_tensor, self.iou)
        keep = keep[:self.max_det]

        out = []
        for i in keep:
            i = int(i.item())
            x1, y1, x2, y2 = boxes_tensor[i].tolist()
            out.append([x1, y1, x2, y2, float(scores_tensor[i].item()), classes[i]])

        return out

    # ---------------- batch inference ----------------
    def predict_batch(self, batch: List[str]) -> List[List[List[float]]]:
        results = []
        for path in batch:
            try:
                img_tensor, ratio, w0, h0 = self._preprocess_image(path)
                ort_outs = self.session.run(None, {self.input_name: img_tensor})
                detections = self._postprocess(ort_outs[0], ratio, w0, h0)
                results.append(detections)
            except FileNotFoundError as e:
                log.error(f"Failed to process image {path}: {e}")
                results.append([])
            except Exception as e:
                log.error(f"Error during prediction for {path}: {e}")
                results.append([])
        return results

# ---------------- loader ----------------
def _parse_class_map(candidate: Any) -> Dict[int,int] | None:
    """Robustly parse class map from various input types."""
    if candidate is None:
        return None
    if isinstance(candidate, dict):
        try:
            return {int(k): int(v) for k, v in candidate.items()}
        except Exception:
            return None
    if isinstance(candidate, str):
        try:
            # Try to load as JSON
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return {int(k): int(v) for k,v in parsed.items()}
        except Exception:
            # Fallback to literal evaluation (handles Python dictionary strings)
            try:
                parsed = ast.literal_eval(candidate)
                if isinstance(parsed, dict):
                    return {int(k): int(v) for k,v in parsed.items()}
            except Exception:
                return None
    return None

def load_onnx_detector(cfg: Dict[str, Any]) -> OnnxYoloBatchDetector:
    """Loader function that pulls configuration parameters."""
    # Prioritize model config, then dataset config
    candidate = (cfg.get("model", {}).get("class_map") or 
                 cfg.get("class_map") or 
                 cfg.get("dataset", {}).get("class_map"))
                 
    parsed = _parse_class_map(candidate)
    
    if parsed is None:
        log.warning("No valid class_map found, using identity mapping for first 1000 classes.")
        parsed = {i:i for i in range(1000)}
        
    # Get configuration values
    model_cfg = cfg.get("model", {})
    conf_threshold = float(model_cfg.get("conf_threshold", 0.25) or 0.25)
    
    # Allow explicit conf in the main config block if not in model block
    if conf_threshold == 0.25:
        conf_threshold = float(cfg.get("conf_threshold", 0.25) or 0.25)
        
    return OnnxYoloBatchDetector(
        weights=model_cfg.get("weights", cfg.get("model_path", "")),
        dataset_class_map=parsed,
        conf=conf_threshold,
        iou=float(model_cfg.get("iou_threshold", 0.45) or 0.45),
        imgsz=int(model_cfg.get("imgsz", 640) or 640),
        device=model_cfg.get("device")
    )
