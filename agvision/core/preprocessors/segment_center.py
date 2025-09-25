import time
import os
from pathlib import Path
from typing import Dict, Any, Optional, List
import numpy as np
from PIL import Image
import logging
import cv2

from agvision.core.preprocessors.protocol import ImageAlgorithm, ImageBatch, RunnerResult
from agvision.core.preprocessors.registry import register_algorithm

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

def _largest_contour_rect_from_otsu(gray: np.ndarray, expand=1.15):
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel, iterations=1)
    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 10:
        return None
    x,y,w,h = cv2.boundingRect(largest)
    cx = x + w/2; cy = y + h/2
    w = int(w * expand); h = int(h * expand)
    x = int(max(0, cx - w/2)); y = int(max(0, cy - h/2))
    return x, y, int(w), int(h)

def grabcut_extract_mask(image: np.ndarray, iter_count: int = 5, rect_multiplier: float = 0.6):
    img = image.copy()
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    rect = _largest_contour_rect_from_otsu(gray, expand=1.15)
    if rect is None:
        min_side = min(h, w)
        box_size = int(min_side * rect_multiplier)
        cx, cy = w // 2, h // 2
        x = max(0, cx - box_size // 2)
        y = max(0, cy - box_size // 2)
        rect = (x, y, box_size, box_size)

    mask = np.zeros((h, w), dtype=np.uint8)
    bgdModel = np.zeros((1,65), np.float64)
    fgdModel = np.zeros((1,65), np.float64)

    try:
        cv2.grabCut(img, mask, rect, bgdModel, fgdModel, iterCount=iter_count, mode=cv2.GC_INIT_WITH_RECT)
        fg_mask = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)
    except Exception as e:
        logger.exception("grabCut failed, fallback to Otsu thresh: %s", e)
        _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        fg_mask = (th > 0).astype(np.uint8)
    return fg_mask

class GrabCutAlgorithm:
    name = "grabcut"
    version = "0.1"
    description = "Extract central object with GrabCut and save mask/overlay."

    def config_schema(self):
        return {
            "type": "object",
            "properties": {
                "output_root": {"type": "string"},
                "save_mask": {"type": "boolean"},
                "save_overlay": {"type": "boolean"},
                "save_foreground_png": {"type": "boolean"},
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
        grabcut_iters = int(config.get("grabcut_iters", 5))
        rect_multiplier = float(config.get("rect_multiplier", 0.6))
        overlay_alpha = float(config.get("overlay_alpha", 0.5))

        ts = time.strftime("%Y%m%d-%H%M%S")
        run_dir = os.path.join(output_root, ts)
        preds_dir = os.path.join(run_dir, "predicted_masks")
        overlays_dir = os.path.join(run_dir, "overlays")
        fg_dir = os.path.join(run_dir, "foregrounds")
        ensure_folder(preds_dir); ensure_folder(overlays_dir)
        if save_foreground_png:
            ensure_folder(fg_dir)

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
