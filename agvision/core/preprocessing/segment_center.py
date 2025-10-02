import time
import os
from pathlib import Path
from typing import Dict, Any, Optional, List
import numpy as np
from PIL import Image
import logging
import cv2

from agvision.core.preprocessing.protocol import PreprocessingAlgorithm, ImageBatch, RunnerResult
from agvision.core.preprocessing.registry import register_algorithm

logger = logging.getLogger(__name__)

def ensure_folder(p: str):
    Path(p).mkdir(parents=True, exist_ok=True)

def save_mask_png(mask: np.ndarray, path: str):
    m = mask.astype(np.uint8)
    if m.max() <= 1:
        m = m * 255
    Image.fromarray(m).save(path)

def make_overlay(image: np.ndarray, mask: np.ndarray, alpha=0.5):
    if image.ndim == 2:
        image = np.repeat(image[:, :, None], 3, axis=2)
    img = Image.fromarray(image.astype(np.uint8)).convert("RGBA")
    h, w = mask.shape[:2]
    overlay = Image.new("RGBA", (w,h), (0,0,0,0))
    mask_uint8 = (mask.astype(np.uint8) if mask.dtype != np.uint8 else mask)
    if mask_uint8.max() > 1:
        mask_uint8 = (mask_uint8 > 127).astype(np.uint8)
    cls_mask = Image.fromarray((mask_uint8 * 255).astype(np.uint8))
    color_layer = Image.new("RGBA", (w,h), (255,0,0,int(255*alpha)))
    overlay.paste(color_layer, (0,0), cls_mask)
    blended = Image.alpha_composite(img, overlay)
    return blended.convert("RGB")

def extract_object_from_mask(image: np.ndarray, mask: np.ndarray, background_color=(255, 255, 255)):
    """Extract the object from image using the mask, preserving original colors of the object"""
    if image.ndim == 2:
        image = np.repeat(image[:, :, None], 3, axis=2)
    
    # Ensure mask is binary and same spatial dimensions as image
    mask_binary = (mask > 0).astype(bool)
    
    # Create output with white background
    h, w = mask_binary.shape[:2]
    extracted = np.full((h, w, 3), background_color, dtype=np.uint8)
    
    # Copy original object pixels where mask is True
    extracted[mask_binary] = image[mask_binary]
    
    return extracted

def _score_contour_centrality(contour, img_shape):
    """Score contour based on size, position and centrality"""
    h, w = img_shape[:2]
    center_x, center_y = w // 2, h // 2
    
    # Get contour properties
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
    
    # Combined score: centrality is most important, then size, then aspect
    combined_score = (centrality_score * 0.5 + size_score * 0.3 + aspect_score * 0.2)
    
    return combined_score

def _post_process_mask(mask: np.ndarray, img_shape):
    """Clean up the mask to focus on the central object"""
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

def _best_contour_rect_from_otsu(gray: np.ndarray, expand=1.15):
    """Find the best contour based on centrality, size and shape"""
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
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
    best_contour = max(valid_contours, key=lambda c: _score_contour_centrality(c, gray.shape))
    
    x, y, w, h = cv2.boundingRect(best_contour)
    cx = x + w/2; cy = y + h/2
    w = int(w * expand); h = int(h * expand)
    x = int(max(0, cx - w/2)); y = int(max(0, cy - h/2))
    return x, y, int(w), int(h)

def _validate_grabcut_rect(rect, img_shape):
    """Validate that rectangle is suitable for GrabCut"""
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

def grabcut_extract_mask(image: np.ndarray, iter_count: int = 5, rect_multiplier: float = 0.7):
    img = image.copy()
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    
    # Try to find object-based rectangle first
    rect = _best_contour_rect_from_otsu(gray, expand=1.2)
    
    # If not found or invalid, create a centered rectangle
    if rect is None or not _validate_grabcut_rect(rect, img.shape):
        min_side = min(h, w)
        # Ensure minimum useful size
        box_size = max(50, int(min_side * rect_multiplier))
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
    if not _validate_grabcut_rect(rect, img.shape):
        logger.warning("Could not create valid GrabCut rectangle, using Otsu fallback")
        _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        fg_mask = (th > 0).astype(np.uint8)
        return fg_mask

    mask = np.zeros((h, w), dtype=np.uint8)
    bgdModel = np.zeros((1,65), np.float64)
    fgdModel = np.zeros((1,65), np.float64)

    try:
        # Convert RGB to BGR for grabCut (OpenCV expects BGR)
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        cv2.grabCut(img_bgr, mask, rect, bgdModel, fgdModel, iterCount=iter_count, mode=cv2.GC_INIT_WITH_RECT)
        fg_mask = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)
        logger.info("GrabCut succeeded with rectangle: %s", rect)
    except Exception as e:
        logger.exception("grabCut failed, fallback to Otsu thresh: %s", e)
        _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        fg_mask = (th > 0).astype(np.uint8)
    
    # Apply post-processing to focus on central object
    fg_mask = _post_process_mask(fg_mask, img.shape)
    
    return fg_mask

class GrabCutAlgorithm(PreprocessingAlgorithm):
    name = "grabcut"
    version = "0.3"
    description = "Extract central object with GrabCut. Smart contour selection and post-processing for central object focus."

    def config_schema(self):
        return {
            "type": "object",
            "properties": {
                "output_root": {"type": "string"},
                "save_mask": {"type": "boolean"},
                "save_overlay": {"type": "boolean"},
                "save_foreground_png": {"type": "boolean"},
                "save_extracted_object": {"type": "boolean"},
                "use_transparency_method": {"type": "boolean"},
                "grabcut_iters": {"type": "integer"},
                "rect_multiplier": {"type": "number"},
                "overlay_alpha": {"type": "number"}
            }
        }

    def run(self, batch: ImageBatch, config: Dict[str, Any], cancel_token: Any, progress_cb=None) -> RunnerResult:
        start = time.time()
        out_items: List[Dict[str, Any]] = []
        total = len(batch)

        output_root = config.get("output_root", "runs/grabcut")
        save_mask = bool(config.get("save_mask", True))
        save_overlay = bool(config.get("save_overlay", True))
        save_foreground_png = bool(config.get("save_foreground_png", False))
        save_extracted_object = bool(config.get("save_extracted_object", True))
        grabcut_iters = int(config.get("grabcut_iters", 5))
        rect_multiplier = float(config.get("rect_multiplier", 0.6))
        overlay_alpha = float(config.get("overlay_alpha", 0.5))

        ts = time.strftime("%Y%m%d-%H%M%S")
        run_dir = os.path.join(output_root, ts)
        preds_dir = os.path.join(run_dir, "predicted_masks")
        overlays_dir = os.path.join(run_dir, "overlays")
        fg_dir = os.path.join(run_dir, "foregrounds")
        extracted_dir = os.path.join(run_dir, "extracted_objects")
        ensure_folder(preds_dir); ensure_folder(overlays_dir)
        if save_foreground_png:
            ensure_folder(fg_dir)
        if save_extracted_object:
            ensure_folder(extracted_dir)

        errors = []
        processed = 0

        for i, it in enumerate(batch):
            if callable(cancel_token) and cancel_token():
                # partial
                duration = time.time() - start
                metrics = {"processed_count": processed, "duration_sec": duration, "throughput_img_per_sec": processed / max(duration,1e-6)}
                artifacts = {"processed_images_dir": run_dir}
                return {"metrics": metrics, "artifacts": artifacts, "items": out_items, "status": "partial", "errors": errors}

            try:
                sid = it.get("id", f"sample_{i}")
                img = it["image"]
                if isinstance(img, Image.Image):
                    img_np = np.array(img.convert("RGB"))
                else:
                    img_np = np.array(img)
                    # Convert from BGR to RGB if this is a numpy array from OpenCV
                    if img_np.ndim == 3 and img_np.shape[2] == 3:
                        img_np = cv2.cvtColor(img_np, cv2.COLOR_BGR2RGB)
                
                if img_np.dtype != np.uint8:
                    img_np = img_np.astype(np.uint8)

                mask = grabcut_extract_mask(img_np, iter_count=grabcut_iters, rect_multiplier=rect_multiplier)
                # save mask
                if save_mask:
                    save_mask_png((mask*255).astype(np.uint8), os.path.join(preds_dir, f"{sid}.png"))
                # save overlay
                overlay_img = None
                if save_overlay:
                    overlay_img = make_overlay(img_np, mask, alpha=overlay_alpha)
                    overlay_img.save(os.path.join(overlays_dir, f"{sid}.jpg"))
                # save foreground png optional
                if save_foreground_png:
                    rgba = np.dstack([img_np, (mask*255).astype(np.uint8)])
                    Image.fromarray(rgba).save(os.path.join(fg_dir, f"{sid}.png"))
                # save extracted object
                if save_extracted_object:
                    extracted_obj = extract_object_from_mask(img_np, mask)
                    Image.fromarray(extracted_obj).save(os.path.join(extracted_dir, f"{sid}.png"))

                out_items.append({"id": sid, "output_image": mask, "meta": {}})
                processed += 1
                if progress_cb:
                    try:
                        progress_cb(processed, total)
                    except Exception:
                        pass
            except Exception as e:
                logger.exception("Failed processing item %s", it.get("id", i))
                errors.append({"code": "PROCESS_ERROR", "message": str(e)})

        duration = time.time() - start
        metrics = {"processed_count": processed, "duration_sec": duration, "throughput_img_per_sec": processed / max(duration,1e-6)}
        artifacts = {"processed_images_dir": run_dir}
        status = "ok" if len(errors) == 0 else "partial"
        return {"metrics": metrics, "artifacts": artifacts, "items": out_items, "status": status, "errors": errors}

# register on import
register_algorithm(GrabCutAlgorithm())
