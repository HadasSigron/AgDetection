from __future__ import annotations
import os
import time
import logging
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

def resize_max(img: np.ndarray, max_size: int = 800):
    h, w = img.shape[:2]
    scale = 1.0
    if max(h, w) > max_size:
        scale = max_size / float(max(h, w))
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    logger.debug("resize_max: orig (h,w)=%s, scale=%s", (h, w), scale)
    return img, scale

def find_best_center_contour(gray):
    """Return best contour or None. Robust to empty threshold results."""
    # equalize / CLAHE to improve contrast
    try:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        gray_eq = clahe.apply(gray)
    except Exception:
        gray_eq = gray

    blur = cv2.GaussianBlur(gray_eq, (5,5), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # handle empty slices safely
    fg_px = gray[th == 255]
    bg_px = gray[th == 0]
    fg_mean = float(np.mean(fg_px)) if fg_px.size > 0 else float("inf")
    bg_mean = float(np.mean(bg_px)) if bg_px.size > 0 else float("-inf")
    if fg_mean < bg_mean:
        th = 255 - th

    # morphological cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=2)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    h, w = gray.shape[:2]
    cx, cy = w/2.0, h/2.0
    best, best_score = None, float('inf')
    for c in contours:
        area = cv2.contourArea(c)
        if area < 50:
            continue
        M = cv2.moments(c)
        if M.get('m00', 0) == 0:
            continue
        mx = M['m10']/M['m00']; my = M['m01']/M['m00']
        dist2 = (mx-cx)**2 + (my-cy)**2
        score = dist2 / (area + 1e-6)
        if score < best_score:
            best_score = score
            best = c
    return best

def hsv_red_fallback(img_bgr: np.ndarray):
    """Fallback simple color segmentation for red objects (returns binary mask 0/1 uint8)."""
    logger.info("Running HSV fallback segmentation (red color)")
    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lower1 = np.array([0, 60, 40])
    upper1 = np.array([10, 255, 255])
    lower2 = np.array([160, 60, 40])
    upper2 = np.array([180, 255, 255])
    m1 = cv2.inRange(img_hsv, lower1, upper1)
    m2 = cv2.inRange(img_hsv, lower2, upper2)
    mask = cv2.bitwise_or(m1, m2)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask_bin = (mask > 0).astype("uint8")
    logger.debug("hsv_red_fallback: mask sum = %s", int(mask_bin.sum()))
    return mask_bin

def auto_grabcut_center(img_bgr: np.ndarray, expand_factor: float = 1.2, iterCount: int = 5, max_resize: int = 800):
    """
    Returns: (mask_full (uint8 0/1), rgba (uint8 B,G,R,A), comp_on_white (BGR uint8))
    """
    orig_h, orig_w = img_bgr.shape[:2]
    img, scale = resize_max(img_bgr, max_resize)
    h, w = img.shape[:2]

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    best_contour = find_best_center_contour(gray)

    if best_contour is not None:
        x, y, ww, hh = cv2.boundingRect(best_contour)
    else:
        rx, ry = int(w * 0.25), int(h * 0.25)
        rw, rh = int(w * 0.5), int(h * 0.5)
        x, y, ww, hh = rx, ry, rw, rh

    ex = int((expand_factor - 1.0) * ww / 2.0)
    ey = int((expand_factor - 1.0) * hh / 2.0)
    rx = max(0, x - ex)
    ry = max(0, y - ey)
    rw = min(w - rx, ww + 2 * ex)
    rh = min(h - ry, hh + 2 * ey)
    rect = (rx, ry, rw, rh)

    # ---------- improved GrabCut flow: try mask-init first, then rect, with retries ----------
    mask_full = None
    used_method = None

    # prepare small threshold-init mask (CLAHE + Otsu), used for GC_INIT_WITH_MASK
    try:
        gray_small = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # improve contrast with CLAHE (robust to different lighting)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray_eq = clahe.apply(gray_small)

        # Otsu threshold on equalized gray
        _, th_small = cv2.threshold(gray_eq, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # heuristic: if foreground looks darker than background, invert
        fg_px = gray_small[th_small == 255]
        bg_px = gray_small[th_small == 0]
        if fg_px.size > 0 and bg_px.size > 0 and float(np.mean(fg_px)) < float(np.mean(bg_px)):
            th_small = 255 - th_small

        # morphological cleanup: kernel size scaled with image size (robust across resolutions)
        ksize = max(3, min(img.shape[0] // 50, img.shape[1] // 50))
        morph_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        th_small = cv2.morphologyEx(th_small, cv2.MORPH_CLOSE, morph_k, iterations=2)
        th_small = cv2.morphologyEx(th_small, cv2.MORPH_OPEN, morph_k, iterations=1)

        # distance transform -> sure foreground (core of object)
        dist = cv2.distanceTransform((th_small > 0).astype(np.uint8), cv2.DIST_L2, 5)
        maxd = float(dist.max()) if dist.size > 0 else 0.0
        # threshold relative to max distance (tunable)
        sure_fg = (dist > (0.4 * maxd)).astype(np.uint8) * 255

        # sure background by dilating inverted mask (makes background confident area)
        sure_bg = cv2.dilate((th_small == 0).astype(np.uint8), morph_k, iterations=3).astype(np.uint8) * 255

        # ensure exclusivity: remove any sure_fg pixels marked by sure_bg (safety)
        sure_fg[sure_bg == 255] = 0

        # unknown region
        unknown = cv2.subtract((th_small > 0).astype(np.uint8) * 255, sure_fg)

        # build GrabCut mask: default probable background; set sure fg/bg explicitly
        gc_mask_small = np.full(th_small.shape, cv2.GC_PR_BGD, dtype=np.uint8)
        gc_mask_small[sure_bg == 255] = cv2.GC_BGD
        gc_mask_small[sure_fg == 255] = cv2.GC_FGD
        gc_mask_small[unknown == 255] = cv2.GC_PR_FGD

        # debug/log counts
        logger.debug(
            "trimap created: sure_fg=%d, sure_bg=%d, unknown=%d",
            int((sure_fg > 0).sum()),
            int((sure_bg > 0).sum()),
            int((unknown > 0).sum())
        )

        # sanity: if there's not at least one sure_fg AND one sure_bg, don't try mask-init
        if (sure_fg > 0).sum() == 0 or (sure_bg > 0).sum() == 0:
            logger.debug("Trimap insufficient (no sure_fg or no sure_bg) -> skipping mask-init")
            gc_mask_small = None

    except Exception as e:
        logger.debug("Failed to prepare mask-init: %s", e)
        gc_mask_small = None

    # attempt 1: try grabCut with mask-init (if available), with a small retry loop
    attempts = 3
    for attempt in range(attempts):
        try:
            bgModel = np.zeros((1, 65), np.float64)
            fgModel = np.zeros((1, 65), np.float64)
            if gc_mask_small is not None and gc_mask_small.sum() > 0:
                # resize mask-init to current img size (it already matches img if created from img)
                init_mask = gc_mask_small.copy()
                tmp_mask = init_mask.copy()
                cv2.grabCut(img, tmp_mask, None, bgModel, fgModel, iterCount, cv2.GC_INIT_WITH_MASK)
                mask2 = np.where((tmp_mask == 2) | (tmp_mask == 0), 0, 1).astype('uint8')
            else:
                # no valid init mask -> fallback to rect-init (will be attempted below if this raises)
                raise RuntimeError("no init mask available for GC_INIT_WITH_MASK")

            # postprocess
            kernel2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            mask2 = cv2.morphologyEx(mask2, cv2.MORPH_CLOSE, kernel2, iterations=1)
            mask2 = cv2.morphologyEx(mask2, cv2.MORPH_OPEN, kernel2, iterations=1)

            # scale back to original size
            if scale != 1.0:
                mask_full = cv2.resize(mask2, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
            else:
                mask_full = mask2

            if mask_full.sum() == 0 or mask_full.sum() == mask_full.size:
                raise RuntimeError("grabCut (mask-init) produced trivial mask")
            used_method = "grabcut_with_mask"
            break
        except Exception as e:
            logger.debug("grabCut with mask-init attempt %d failed: %s", attempt + 1, e)
            # relax mask: dilate init mask and retry
            if gc_mask_small is not None:
                try:
                    gc_mask_small = cv2.dilate(gc_mask_small, morph_k, iterations=1)
                except Exception:
                    pass
            # next attempt

    # attempt 2: if no mask_full yet, try the rect-based GrabCut (existing behavior) with retries
    if mask_full is None:
        for attempt in range(attempts):
            try:
                mask = np.zeros(img.shape[:2], np.uint8)
                bgModel = np.zeros((1, 65), np.float64)
                fgModel = np.zeros((1, 65), np.float64)
                # possibly expand rect on retries
                try_rx, try_ry, try_rw, try_rh = rect
                expand_try = 1.0 + 0.25 * attempt  # 1.0, 1.25, 1.5
                ex = int((expand_try - 1.0) * try_rw / 2.0)
                ey = int((expand_try - 1.0) * try_rh / 2.0)
                rrx = max(0, try_rx - ex)
                rry = max(0, try_ry - ey)
                rrw = min(w - rrx, try_rw + 2 * ex)
                rrh = min(h - rry, try_rh + 2 * ey)
                cv2.grabCut(img, mask, (rrx, rry, rrw, rrh), bgModel, fgModel, iterCount + attempt * 2,
                            cv2.GC_INIT_WITH_RECT)
                mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8')
                kernel2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                mask2 = cv2.morphologyEx(mask2, cv2.MORPH_CLOSE, kernel2, iterations=1)
                mask2 = cv2.morphologyEx(mask2, cv2.MORPH_OPEN, kernel2, iterations=1)
                if scale != 1.0:
                    mask_full = cv2.resize(mask2, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
                else:
                    mask_full = mask2
                if mask_full.sum() == 0 or mask_full.sum() == mask_full.size:
                    raise RuntimeError("grabCut (rect-init) produced trivial mask")
                used_method = "grabcut"
                break
            except Exception as e:
                logger.debug("grabCut rect-init attempt %d failed: %s", attempt + 1, e)
                continue

    # final fallback: HSV color segment
    if mask_full is None:
        logger.warning("All grabCut attempts failed - falling back to HSV.")
        mask_full = hsv_red_fallback(img_bgr)
        if mask_full.shape != (orig_h, orig_w):
            mask_full = cv2.resize(mask_full, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
        used_method = "hsv_fallback"

    alpha = (mask_full * 255).astype(np.uint8)
    b, g, r = cv2.split(img_bgr)
    rgba = cv2.merge([b, g, r, alpha])
    white_bg = np.ones_like(img_bgr, dtype=np.uint8) * 255
    comp = img_bgr.copy()
    for c in range(3):
        comp[:, :, c] = img_bgr[:, :, c] * (mask_full) + white_bg[:, :, c] * (1 - mask_full)

    return mask_full.astype("uint8"), rgba, comp, used_method

# --- plugin class ----------------------------------------------------------

class SegmentCenterPreprocessor:
    """
    Preprocessor plugin that extracts the centered object mask using grabCut + HSV fallback.
    Conforms to the preprocessor contract: run(batch, config, cancel_token, progress_cb) -> RunnerResult-like dict.
    """

    name = "segment_center"
    version = "0.1"
    description = "Segment center (grabCut + HSV fallback)"
    key = "segment_center"
    label = "Segment center (grabCut + HSV fallback)"

    @staticmethod
    def config_schema() -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "expand_factor": {"type": "number", "default": 1.2},
                "iterCount": {"type": "integer", "default": 5, "minimum": 1, "maximum": 20},
                "max_resize": {"type": "integer", "default": 800},
                "save_outputs": {"type": "boolean", "default": True},
                # optionally let caller specify run dir
                "output_root": {"type": "string", "default": None}
            }
        }

    def _ensure_out_dir(self, output_root: Optional[str]) -> str:
        ts = int(time.time())
        if output_root:
            run_root = os.path.join(output_root, f"{self.key}", str(ts))
        else:
            run_root = os.path.join("runs", "preproc", self.key, str(ts))
        os.makedirs(run_root, exist_ok=True)
        return run_root

    def run(self, batch: List[Dict[str, Any]], config: Dict[str, Any], cancel_token=None, progress_cb=None):
        """
        batch: list of {"id": str, "image": np.ndarray (HxWxC BGR), "meta": dict}
        config: keys as in config_schema()
        cancel_token: callable() or object with is_set() method
        progress_cb: function(processed, total)
        """
        start = time.time()
        expand_factor = float(config.get("expand_factor", 1.2))
        iterCount = int(config.get("iterCount", 5))
        max_resize = int(config.get("max_resize", 800))
        save_outputs = bool(config.get("save_outputs", True))
        output_root = config.get("output_root", None)

        out_dir = self._ensure_out_dir(output_root)
        masks_dir = os.path.join(out_dir, "masks")
        cut_dir = os.path.join(out_dir, "cut_rgba")
        comp_dir = os.path.join(out_dir, "on_white")
        if save_outputs:
            os.makedirs(masks_dir, exist_ok=True)
            os.makedirs(cut_dir, exist_ok=True)
            os.makedirs(comp_dir, exist_ok=True)

        items = []
        total = len(batch)
        processed = 0
        errors: List[Dict[str, Any]] = []

        def _is_cancelled(tok):
            if tok is None:
                return False
            if hasattr(tok, "is_set") and callable(tok.is_set):
                return tok.is_set()
            if callable(tok):
                return tok()
            if hasattr(tok, "cancelled"):
                return bool(getattr(tok, "cancelled"))
            return False

        for idx, rec in enumerate(batch):
            if _is_cancelled(cancel_token):
                logger.info("SegmentCenterPreprocessor: cancelled after %d items", processed)
                break
            img = rec.get("image")
            img_id = rec.get("id", f"sample_{idx}")
            try:
                mask, rgba, comp, method = auto_grabcut_center(img, expand_factor=expand_factor, iterCount=iterCount, max_resize=max_resize)
                mask_path = None; rgba_path = None; comp_path = None
                if save_outputs:
                    mask_path = os.path.join(masks_dir, f"{img_id}_mask.png")
                    rgba_path = os.path.join(cut_dir, f"{img_id}_cut.png")
                    comp_path = os.path.join(comp_dir, f"{img_id}_on_white.png")
                    # mask *255 -> uint8
                    cv2.imwrite(mask_path, (mask * 255).astype(np.uint8))
                    # rgba may have 4 channels
                    cv2.imwrite(rgba_path, rgba)
                    cv2.imwrite(comp_path, comp)
                items.append({
                    "id": img_id,
                    "mask_path": mask_path,
                    "rgba_path": rgba_path,
                    "comp_path": comp_path,
                    "method": method
                })
            except Exception as e:
                logger.exception("Error processing image %s: %s", img_id, e)
                errors.append({"code": "PROCESSING_ERROR", "message": str(e), "sample_id": img_id})
            processed += 1
            if progress_cb:
                try:
                    progress_cb(processed, total)
                except Exception:
                    pass

        duration = time.time() - start
        metrics = {
            "processed_count": float(processed),
            "duration_sec": float(duration),
            "throughput_img_per_sec": float(processed) / max(duration, 1e-6),
            "avg_latency_ms": (float(duration) / max(processed, 1e-9)) * 1000.0
        }
        artifacts = {
            "run_dir": out_dir,
            "masks_dir": masks_dir,
            "cut_dir": cut_dir,
            "comp_dir": comp_dir
        }
        status = "ok" if (len(errors) == 0 and processed == total) else ("partial" if processed > 0 else "failed")
        result = {
            "metrics": metrics,
            "artifacts": artifacts,
            "items": items,
            "status": status,
            "errors": errors or None
        }
        return result


# --- register in registry (tries both recommended names) ------------------

def _try_register(plugin):
    # Try preprocessor registry first (recommended)
    try:
        from agvision.core.preprocessors.registry import register_preprocessor
        register_preprocessor(plugin.key, plugin)
        logger.info("Registered preprocessor %s via core.preprocessors.registry", plugin.key)
        return True
    except Exception:
        pass
    return False

# instantiate & register
try:
    _plugin = SegmentCenterPreprocessor()
except Exception:
    _plugin = None

if _plugin is not None:
    import logging
    log = logging.getLogger(__name__)
    reg_key = getattr(_plugin, "key", None) or getattr(_plugin, "name", None)

    # 1) Try relative registry API first (when module imported as package)
    try:
        from .registry import register_preprocessor
        register_preprocessor(reg_key, _plugin)
        log.info("Registered preprocessor %s via .registry.register_preprocessor", reg_key)
    except Exception as e1:
        log.debug("Relative registry.register_preprocessor failed: %s", e1)
        # 2) Try relative register_algorithm (common in your repo)
        try:
            from .registry import register_algorithm
            try:
                register_algorithm(_plugin)
            except TypeError:
                # some impls expect (key, plugin)
                register_algorithm(reg_key, _plugin)
            log.info("Registered preprocessor %s via .registry.register_algorithm", reg_key)
        except Exception as e2:
            log.debug("Relative registry.register_algorithm failed: %s", e2)
            # 3) Try absolute import using package path
            try:
                from agvision.core.preprocessors.registry import register_preprocessor as rp_abs
                rp_abs(reg_key, _plugin)
                log.info("Registered preprocessor %s via agvision.core.preprocessors.registry.register_preprocessor", reg_key)
            except Exception as e3:
                log.debug("Abs register_preprocessor failed: %s", e3)
                try:
                    from agvision.core.preprocessors.registry import register_algorithm as ra_abs
                    try:
                        ra_abs(_plugin)
                    except TypeError:
                        ra_abs(reg_key, _plugin)
                    log.info("Registered preprocessor %s via agvision.core.preprocessors.registry.register_algorithm", reg_key)
                except Exception as e4:
                    log.debug("Abs register_algorithm failed: %s", e4)
