# agvision/core/models/grabcut_segmenter.py
"""
GrabCut segmenter wrapper - wraps the classical GrabCut algorithm as a 'model'
so it can be used in benchmarks and compared with AI models.
"""

from __future__ import annotations
from typing import Any, Dict, List
from pathlib import Path
import numpy as np
import cv2
from PIL import Image

from .registry import register_segmenter


class GrabCutSegmenter:
    """
    Wrapper for GrabCut classical segmentation algorithm.
    Implements the same interface as AI models (predict_batch) so it can be
    benchmarked and compared fairly.
    """
    
    def __init__(self, device: str = "cpu", grabcut_iters: int = 5, 
                 rect_multiplier: float = 0.6) -> None:
        """
        Args:
            device: Ignored (for compatibility with other models)
            grabcut_iters: Number of GrabCut iterations
            rect_multiplier: Rectangle size multiplier for initialization
        """
        self.device = device
        self.grabcut_iters = grabcut_iters
        self.rect_multiplier = rect_multiplier
    
    def _preprocess_image(self, path: str) -> np.ndarray:
        """Load and prepare image for GrabCut."""
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Image not found: {path}")
        # Convert BGR to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img
    
    def _post_process_mask(self, mask: np.ndarray, img_shape) -> np.ndarray:
        """Clean up the mask to focus on the central object."""
        h, w = img_shape[:2]
        
        # Remove small components and noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        cleaned = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, kernel, iterations=2)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=1)
        
        # Find connected components
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
        
        if num_labels <= 1:  # Only background
            return mask
        
        # Score components by centrality and size (skip background label 0)
        best_score = 0
        best_label = 0
        center_x, center_y = w // 2, h // 2
        
        for label in range(1, num_labels):
            area = stats[label, cv2.CC_STAT_AREA]
            cent_x, cent_y = centroids[label]
            
            # Distance from center
            dist_from_center = np.sqrt((cent_x - center_x)**2 + (cent_y - center_y)**2)
            max_dist = np.sqrt(center_x**2 + center_y**2)
            centrality_score = 1.0 - (dist_from_center / max_dist)
            
            # Size score
            size_score = area / (w * h)
            
            # Combined score
            score = centrality_score * 0.7 + size_score * 0.3
            
            if score > best_score:
                best_score = score
                best_label = label
        
        # Create mask with only the best component
        if best_label > 0:
            final_mask = (labels == best_label).astype(np.uint8)
        else:
            final_mask = mask
        
        return final_mask
    
    def _best_contour_rect_from_otsu(self, gray: np.ndarray, expand: float = 1.15):
        """Find the best contour based on centrality, size and shape."""
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        th = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel, iterations=1)
        contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return None
        
        # Filter contours by minimum area
        min_area = gray.shape[0] * gray.shape[1] * 0.01  # At least 1% of image
        valid_contours = [c for c in contours if cv2.contourArea(c) > min_area]
        
        if not valid_contours:
            return None
        
        # Score all valid contours and pick the best
        def score_contour_centrality(contour, img_shape):
            h, w = img_shape[:2]
            center_x, center_y = w // 2, h // 2
            
            area = cv2.contourArea(contour)
            x, y, cont_w, cont_h = cv2.boundingRect(contour)
            cont_center_x = x + cont_w // 2
            cont_center_y = y + cont_h // 2
            
            # Distance from image center (normalized)
            dist_from_center = np.sqrt((cont_center_x - center_x)**2 + (cont_center_y - center_y)**2)
            max_dist = np.sqrt(center_x**2 + center_y**2)
            centrality_score = 1.0 - (dist_from_center / max_dist)
            
            # Size score (normalized by image area)
            size_score = area / (w * h)
            
            # Aspect ratio score (prefer more square objects, but not too strict)
            aspect_ratio = cont_w / max(cont_h, 1)
            if aspect_ratio > 1:
                aspect_ratio = 1 / aspect_ratio
            aspect_score = aspect_ratio * 0.5 + 0.5  # Range 0.5-1.0
            
            # Combined score
            return centrality_score * 0.5 + size_score * 0.3 + aspect_score * 0.2
        
        best_contour = max(valid_contours, key=lambda c: score_contour_centrality(c, gray.shape))
        
        x, y, w, h = cv2.boundingRect(best_contour)
        cx = x + w / 2
        cy = y + h / 2
        w = int(w * expand)
        h = int(h * expand)
        x = int(max(0, cx - w / 2))
        y = int(max(0, cy - h / 2))
        return x, y, int(w), int(h)
    
    def _validate_grabcut_rect(self, rect, img_shape):
        """Validate that rectangle is suitable for GrabCut."""
        h, w = img_shape[:2]
        x, y, rect_w, rect_h = rect
        
        # Ensure rectangle is within image bounds
        if x < 0 or y < 0 or x + rect_w > w or y + rect_h > h:
            return False
        
        # Ensure minimum size for reliable GMM training (at least 50x50)
        if rect_w < 50 or rect_h < 50:
            return False
        
        # Ensure rectangle doesn't cover too much of the image (max 80%)
        if rect_w * rect_h > 0.8 * w * h:
            return False
        
        # Ensure rectangle has sufficient border area for background samples
        border_size = min(10, min(rect_w, rect_h) // 10)
        if x < border_size or y < border_size or x + rect_w + border_size > w or y + rect_h + border_size > h:
            return False
        
        return True
    
    def _extract_mask(self, img: np.ndarray) -> np.ndarray:
        """Run GrabCut algorithm on a single image."""
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        
        # Try to find object-based rectangle first
        rect = self._best_contour_rect_from_otsu(gray, expand=1.2)
        
        # If not found or invalid, create a centered rectangle
        if rect is None or not self._validate_grabcut_rect(rect, img.shape):
            min_side = min(h, w)
            # Ensure minimum useful size
            box_size = max(50, int(min_side * self.rect_multiplier))
            # Ensure we don't exceed 70% of image
            box_size = min(box_size, int(min_side * 0.7))
            
            cx, cy = w // 2, h // 2
            x = max(10, cx - box_size // 2)  # Leave border for background
            y = max(10, cy - box_size // 2)
            
            # Adjust if rectangle goes out of bounds
            if x + box_size > w - 10:
                x = w - box_size - 10
            if y + box_size > h - 10:
                y = h - box_size - 10
                
            rect = (x, y, box_size, box_size)
        
        # Final validation
        if not self._validate_grabcut_rect(rect, img.shape):
            # Fallback: use Otsu thresholding
            _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            return (th > 0).astype(np.uint8)
        
        mask = np.zeros((h, w), dtype=np.uint8)
        bgdModel = np.zeros((1, 65), np.float64)
        fgdModel = np.zeros((1, 65), np.float64)
        
        try:
            # Convert RGB to BGR for grabCut (OpenCV expects BGR)
            img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            cv2.grabCut(img_bgr, mask, rect, bgdModel, fgdModel, 
                       iterCount=self.grabcut_iters, mode=cv2.GC_INIT_WITH_RECT)
            fg_mask = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)
        except Exception:
            # Fallback: use Otsu thresholding
            _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            fg_mask = (th > 0).astype(np.uint8)
        
        # Apply post-processing to focus on central object
        fg_mask = self._post_process_mask(fg_mask, img.shape)
        
        return fg_mask
    
    def predict(self, path: str) -> np.ndarray:
        """Predict mask for a single image."""
        img = self._preprocess_image(path)
        return self._extract_mask(img)
    
    def predict_batch(self, paths: List[str]) -> List[np.ndarray]:
        """Predict masks for a batch of images."""
        masks: List[np.ndarray] = []
        for p in paths:
            mask = self.predict(p)
            masks.append(mask)
        return masks


@register_segmenter("grabcut")
def load_grabcut_segmenter(cfg: Dict[str, Any]) -> GrabCutSegmenter:
    """
    Loader entry registered for 'grabcut' format.
    
    Expected cfg keys:
      - device: str (ignored, for compatibility)
      - grabcut_iters: int (optional; number of iterations, default 5)
      - rect_multiplier: float (optional; rectangle size multiplier, default 0.6)
    """
    device = str(cfg.get("device", "cpu"))
    grabcut_iters = int(cfg.get("grabcut_iters", 5))
    rect_multiplier = float(cfg.get("rect_multiplier", 0.6))
    
    return GrabCutSegmenter(
        device=device,
        grabcut_iters=grabcut_iters,
        rect_multiplier=rect_multiplier
    )

