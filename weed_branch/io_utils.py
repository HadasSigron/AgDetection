from __future__ import annotations
from pathlib import Path
from typing import List, Tuple, Optional
import re
import numpy as np
from PIL import Image


def collect_pairs(images_dir: str, masks_dir: str, limit: Optional[int] = None) -> List[Tuple[str, str]]:
    """
    משדך תמונה למסכה לפי המזהה בתחילת שם הקובץ, למשל:
    001_image.png  <->  001_annotation.png
    """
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
    """טוען תמונה כ-RGB, החזרה כ-np.uint8 [H,W,3]."""
    arr = np.array(Image.open(path).convert("RGB"))
    return arr


def load_mask_bool(path: str) -> np.ndarray:
    """
    טוען מסכה בינארית. אם יש 3 ערוצים – True לכל פיקסל עם ערך>0 באחד מהם.
    """
    arr = np.array(Image.open(path))
    if arr.ndim == 3:
        arr = np.any(arr > 0, axis=2)
    else:
        arr = arr > 0
    return arr.astype(bool)


def save_mask_png(path: str, mask_bool: np.ndarray) -> None:
    """שומר מסכה בינארית כ-PNG (0/255)."""
    out = (mask_bool.astype(np.uint8) * 255)
    Image.fromarray(out).save(path)
