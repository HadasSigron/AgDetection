from __future__ import annotations
from pathlib import Path
from typing import List, Tuple, Optional
import re
import numpy as np
from PIL import Image

def collect_pairs(images_dir: str, masks_dir: str, limit: Optional[int] = None) -> List[Tuple[str, str]]:
    img_paths = sorted(Path(images_dir).glob("*.*"))
    msk_paths = sorted(Path(masks_dir).glob("*.*"))

    def is_img(p: Path) -> bool:
        return p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

    def is_mask(p: Path) -> bool:
        return p.suffix.lower() in {".png", ".bmp", ".tif", ".tiff"}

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

def load_image_rgb(path: str) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"))

def _binarize_mask_from_gray(gray: np.ndarray) -> np.ndarray:
    """
    מקבל מסכה בגווני אפור [0..255].
    מחזיר בינארי שבו TRUE = אובייקט (שחור), FALSE = רקע (לבן).
    """
    # סף אמצעי 128, אפשר לשנות אם צריך
    return (gray.astype(np.uint8) < 128)

def load_mask_bool(path: str) -> np.ndarray:
    """
    טוען מסכה בינארית מהקבצים שבתיקיית 'masks':
    המסכה שם בפורמט שחור=אובייקט, לבן=רקע.
    אם הקובץ RGB/צבעוני - נהפוך ל'L' (גווני אפור) ואז נסף כראוי.
    אם בטעות תטעני מסכה צבעונית (אדום/ירוק על שחור), נ fallback לסימון כל פיקסל >0 כאובייקט.
    """
    img = Image.open(path)

    # אם יש ערוץ אלפא, נסיר אותו
    if img.mode in ("RGBA", "LA"):
        img = img.convert("RGB")

    if img.mode == "L":
        gray = np.array(img)
        mask = _binarize_mask_from_gray(gray)
        return mask.astype(bool)

    if img.mode in ("RGB", "P"):  # צבעוני
        # ננסה קודם גווני אפור (מצופה בתיקיית masks)
        gray = np.array(img.convert("L"))
        mask = _binarize_mask_from_gray(gray)

        # אם כמעט ואין פיקסלים חיוביים (דוגמה: קובץ annotation עם צבעים על שחור),
        # נfallback: TRUE לכל פיקסל עם ערך > 0 באחד הערוצים.
        if mask.sum() < 10:  # סף קטן, אפשר להתאים
            rgb = np.array(img)
            mask = np.any(rgb > 0, axis=2)

        return mask.astype(bool)

    # fallback כללי
    arr = np.array(img)
    if arr.ndim == 3:
        return np.any(arr > 0, axis=2).astype(bool)
    return (arr.astype(np.uint8) < 128).astype(bool)

def save_mask_png(path: str, mask_bool: np.ndarray) -> None:
    out = (mask_bool.astype(np.uint8) * 255)
    Image.fromarray(out).save(path)
