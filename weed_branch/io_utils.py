from __future__ import annotations
from pathlib import Path
from typing import List, Tuple, Optional
import re
import numpy as np
from PIL import Image


# ---------------- pairing ----------------

def collect_pairs(images_dir: str, masks_dir: str, limit: Optional[int] = None) -> List[Tuple[str, str]]:
    """
    Match image <-> mask by a numeric ID at the beginning of the filename:
      001_image.png  <->  001_annotation.png
    Works with common image/mask extensions.
    """
    img_paths = sorted(Path(images_dir).glob("*.*"))
    msk_paths = sorted(Path(masks_dir).glob("*.*"))

    def is_img(p: Path) -> bool:
        return p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

    def is_mask(p: Path) -> bool:
        return p.suffix.lower() in {".png", ".bmp", ".tif", ".tiff", ".jpg", ".jpeg"}

    def id_of(p: Path) -> Optional[str]:
        m = re.match(r"^(\d+)", p.stem.lower())
        return m.group(1) if m else None

    mask_by_id = {id_of(m): m for m in msk_paths if is_mask(m)}
    pairs: List[Tuple[str, str]] = []
    for ip in img_paths:
        if not is_img(ip):
            continue
        mid = id_of(ip)
        mp = mask_by_id.get(mid)
        if mp:
            pairs.append((str(ip), str(mp)))
            if limit and len(pairs) >= limit:
                break
    return pairs


# ---------------- image I/O ----------------

def load_image_rgb(path: str) -> np.ndarray:
    """Load RGB as uint8 [H,W,3]."""
    return np.array(Image.open(path).convert("RGB"))


# ---------------- mask loaders ----------------

def _binarize_gray_auto(gray: np.ndarray) -> np.ndarray:
    """
    Turn a grayscale mask [0..255] into boolean foreground mask.
    Heuristic:
      - Compute two candidates:
          dark_foreground  = gray < 128   (object is dark, background is bright)
          bright_foreground = gray >= 128 (object is bright, background is dark)
      - Pick the candidate whose True ratio is in a sane range (1%..80%).
      - If both look odd, fall back to 'dark_foreground'.
    """
    gray = gray.astype(np.uint8)
    cand_dark = gray < 128
    cand_bright = gray >= 128

    rd = float(cand_dark.mean())
    rb = float(cand_bright.mean())

    def sane(r: float) -> bool:
        return 0.01 <= r <= 0.80  # avoid almost-all / almost-none

    if sane(rd) and not sane(rb):
        return cand_dark
    if sane(rb) and not sane(rd):
        return cand_bright
    # if both sane pick the one closer to ~20% (arbitrary balanced choice)
    if sane(rd) and sane(rb):
        return cand_dark if abs(rd - 0.2) <= abs(rb - 0.2) else cand_bright
    # both odd -> default to dark-as-foreground (typical for white bg / black object)
    return cand_dark


def load_mask_bool(path: str) -> np.ndarray:
    """
    Load a binary mask as boolean:
    - Supports grayscale (0..255) and color-annotated masks.
    - Heuristics:
        * Grayscale: pick dark/bright foreground automatically.
        * RGB: start from grayscale heuristic; if nearly empty, fall back to "any channel > 0".
        * If after RGB fallback almost everything is True (>98%), invert (white background case).
    Returns: bool array [H,W] where True = object/weed foreground.
    """
    img = Image.open(path)

    # Drop alpha channel if present
    if img.mode in ("RGBA", "LA"):
        img = img.convert("RGB")

    # Grayscale
    if img.mode == "L":
        gray = np.array(img, dtype=np.uint8)
        mask = _binarize_gray_auto(gray)
        return mask.astype(bool)

    # Palette or RGB -> start with grayscale heuristic
    if img.mode in ("RGB", "P"):
        gray = np.array(img.convert("L"), dtype=np.uint8)
        mask = _binarize_gray_auto(gray)

        # If almost empty (e.g., annotation colors on black background), use color fallback
        if mask.sum() < 10:
            rgb = np.array(img, dtype=np.uint8)
            # consider any pixel with any channel > 0 as "ink"
            mask = (rgb.max(axis=2) > 0)

            # If nearly all pixels are True -> invert (likely white background, dark object)
            if float(mask.mean()) > 0.98:
                mask = ~mask

        return mask.astype(bool)

    # Generic fallback
    arr = np.array(img)
    if arr.ndim == 3:
        mask = (arr.max(axis=2) > 0)
        if float(mask.mean()) > 0.98:
            mask = ~mask
        return mask.astype(bool)
    else:
        return _binarize_gray_auto(arr).astype(bool)


def save_mask_png(path: str, mask_bool: np.ndarray) -> None:
    """Save boolean mask as 0/255 PNG (grayscale)."""
    out = (mask_bool.astype(np.uint8) * 255)
    Image.fromarray(out, mode="L").save(path)
