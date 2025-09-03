import cv2
import numpy as np
import os
import sys
from loguru import logger

# configure logger: console + file
logger.remove()
logger.add(sys.stderr, level="INFO")
logger.add("segment_center.log", rotation="10 MB", level="DEBUG", retention="7 days", enqueue=True)

def resize_max(img, max_size=800):
    h, w = img.shape[:2]
    scale = 1.0
    if max(h, w) > max_size:
        scale = max_size / float(max(h, w))
        img = cv2.resize(img, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_AREA)
    logger.debug("resize_max: orig (h,w)={}, scale={}", (h,w), scale)
    return img, scale

def find_best_center_contour(gray):
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.mean(gray[th==255]) < np.mean(gray[th==0]):
        th = 255 - th
    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        logger.debug("find_best_center_contour: no contours found")
        return None
    h, w = gray.shape[:2]
    cx, cy = w/2.0, h/2.0
    best = None
    best_score = float('inf')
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
    if best is None:
        logger.debug("find_best_center_contour: no suitable contour after filtering")
    else:
        logger.debug("find_best_center_contour: selected contour area={}", cv2.contourArea(best))
    return best

def hsv_red_fallback(img_bgr):
    """Fallback simple color segmentation for red apples (returns binary mask uint8 0/1)."""
    logger.info("Running HSV fallback segmentation (red color)")
    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    # two ranges for red hue
    lower1 = np.array([0, 60, 40])
    upper1 = np.array([10, 255, 255])
    lower2 = np.array([160, 60, 40])
    upper2 = np.array([180, 255, 255])
    m1 = cv2.inRange(img_hsv, lower1, upper1)
    m2 = cv2.inRange(img_hsv, lower2, upper2)
    mask = cv2.bitwise_or(m1, m2)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7,7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask_bin = (mask > 0).astype('uint8')
    logger.debug("hsv_red_fallback: mask sum = {}", int(mask_bin.sum()))
    return mask_bin

def auto_grabcut_center(img_bgr, expand_factor=1.2, iterCount=5, max_resize=800):
    """
    Robust wrapper: tries GrabCut and falls back to HSV color threshold if needed.
    Returns: (mask_full (uint8 0/1), rgba (B,G,R,A), comp_on_white (BGR uint8))
    """
    orig_h, orig_w = img_bgr.shape[:2]
    logger.info("auto_grabcut_center: image size = {}x{}", orig_w, orig_h)
    img, scale = resize_max(img_bgr, max_resize)
    h, w = img.shape[:2]
    logger.debug("Processing at scale {}, size {}x{}", scale, w, h)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    best_contour = find_best_center_contour(gray)

    if best_contour is not None:
        x, y, ww, hh = cv2.boundingRect(best_contour)
        logger.debug("Found center contour: rect = {},{},{},{}", x, y, ww, hh)
    else:
        rx, ry = int(w*0.25), int(h*0.25)
        rw, rh = int(w*0.5), int(h*0.5)
        x, y, ww, hh = rx, ry, rw, rh
        logger.debug("No center contour -> fallback central rect = {},{},{},{}", x, y, ww, hh)

    ex = int((expand_factor - 1.0) * ww / 2.0)
    ey = int((expand_factor - 1.0) * hh / 2.0)
    rx = max(0, x - ex)
    ry = max(0, y - ey)
    rw = min(w - rx, ww + 2 * ex)
    rh = min(h - ry, hh + 2 * ey)
    rect = (rx, ry, rw, rh)
    logger.info("Using rect (x,y,w,h) = {}", rect)

    # try GrabCut
    mask_full = None
    try:
        mask = np.zeros(img.shape[:2], np.uint8)
        bgModel = np.zeros((1,65), np.float64)
        fgModel = np.zeros((1,65), np.float64)
        logger.info("Running cv2.grabCut(iterCount={})", iterCount)
        cv2.grabCut(img, mask, rect, bgModel, fgModel, iterCount, cv2.GC_INIT_WITH_RECT)
        mask2 = np.where((mask==2) | (mask==0), 0, 1).astype('uint8')
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
        mask2 = cv2.morphologyEx(mask2, cv2.MORPH_CLOSE, kernel, iterations=1)
        mask2 = cv2.morphologyEx(mask2, cv2.MORPH_OPEN, kernel, iterations=1)
        # scale back
        if scale != 1.0:
            mask_full = cv2.resize(mask2, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
        else:
            mask_full = mask2
        logger.info("GrabCut produced mask with sum = {}", int(mask_full.sum()))
        # guard: if mask all zeros or all ones -> treat as failure
        if mask_full.sum() == 0 or mask_full.sum() == mask_full.size:
            raise RuntimeError("grabCut returned all-zero/all-one mask")
        used_method = "grabcut"
    except Exception as e:
        logger.warning("GrabCut failed or produced invalid mask: {}. Falling back to HSV.", e)
        # fallback: HSV threshold on original full-size image
        mask_full = hsv_red_fallback(img_bgr)
        used_method = "hsv_fallback"

        # ensure mask_full shape matches original
        if mask_full.shape != (orig_h, orig_w):
            mask_full = cv2.resize(mask_full, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)

    # produce RGBA + composite
    alpha = (mask_full * 255).astype(np.uint8)
    b, g, r = cv2.split(img_bgr)
    rgba = cv2.merge([b, g, r, alpha])
    white_bg = np.ones_like(img_bgr, dtype=np.uint8) * 255
    comp = img_bgr.copy()
    for c in range(3):
        comp[:, :, c] = img_bgr[:, :, c] * (mask_full) + white_bg[:, :, c] * (1 - mask_full)

    logger.info("Segmentation method used: {}", used_method)
    return mask_full.astype('uint8'), rgba, comp

def save_results(input_path, mask, rgba, comp, out_prefix=None):
    if out_prefix is None:
        base_name = os.path.splitext(os.path.basename(input_path))[0]
    else:
        base_name = out_prefix

    # save next to input file
    input_dir = os.path.dirname(os.path.abspath(input_path)) or "."
    mask_path = os.path.join(input_dir, f"{base_name}_mask.png")
    rgba_path = os.path.join(input_dir, f"{base_name}_cut.png")
    comp_path = os.path.join(input_dir, f"{base_name}_on_white.png")

    logger.info("Saving outputs to: {} , {} , {}", mask_path, rgba_path, comp_path)
    cv2.imwrite(mask_path, (mask*255).astype(np.uint8))
    cv2.imwrite(rgba_path, rgba)
    cv2.imwrite(comp_path, comp)

    return mask_path, rgba_path, comp_path

def main(argv):
    if len(argv) < 2:
        print("Usage: python segment_center.py input.jpg [out_prefix]")
        return

    input_path = argv[1]
    out_prefix = argv[2] if len(argv) > 2 else None

    logger.info("Starting segment_center for input: {}", input_path)
    img = cv2.imread(input_path, cv2.IMREAD_COLOR)
    if img is None:
        logger.error("Can't read image: {} (check path and extension)", input_path)
        return

    mask, rgba, comp = auto_grabcut_center(img, expand_factor=1.25, iterCount=5, max_resize=800)
    mask_path, rgba_path, comp_path = save_results(input_path, mask, rgba, comp, out_prefix)
    logger.info("Saved outputs: {}, {}, {}", mask_path, rgba_path, comp_path)
    print("Saved:", mask_path, rgba_path, comp_path)

if __name__ == "__main__":
    main(sys.argv)
