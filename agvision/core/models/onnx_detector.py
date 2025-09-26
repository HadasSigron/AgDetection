from __future__ import annotations
from typing import List, Dict, Any
import time


class SimulatedOnnxDetector:
    """
    Simulate an ONNX detector for testing. Returns empty detections for everything.
    """
    def __init__(self, model_path: str):
        self.model_path = model_path
        self.start_time = None

    def predict_batch(self, batch_samples: List[Dict[str, Any]]) -> List[List[List[float]]]:
        if self.start_time is None:
            self.start_time = time.time()
        return [[] for _ in batch_samples]  # empty detections for each image

    def get_metrics(self) -> Dict[str, float]:
        """Return metrics including duration"""
        if self.start_time is None:
            duration = 0.0
        else:
            duration = time.time() - self.start_time
        
        return {
            "duration": duration,
            "AP@0.5": 0.0,
            "mAP@0.5:0.95": 0.0
        }