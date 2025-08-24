import os
import time
import json
import glob
import cv2
import pandas as pd
import numpy as np
from typing import List, Tuple


def pick_image_column(df: pd.DataFrame) -> str:
    """Best-effort detection of the image path column in a CSV."""
    for c in ["image", "img", "path", "filepath", "filename", "file"]:
        if c in df.columns:
            return c
    return df.columns[0]


def read_split_csv(csv_path: str) -> List[str]:
    """Return a list of image paths (as listed in the CSV)."""
    df = pd.read_csv(csv_path)
    col = pick_image_column(df)
    return df[col].astype(str).tolist()


def yolo_label_path(image_path: str, labels_dir: str) -> str:
    """Return expected YOLO .txt path for a given image filename."""
    name = os.path.splitext(os.path.basename(image_path))[0] + ".txt"
    return os.path.join(labels_dir, name)


def read_yolo_boxes_pixels(label_txt: str, img_w: int, img_h: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Read YOLO-format annotations (class cx cy w h in [0,1]) and convert
    to pixel xyxy boxes + integer class ids.
    """
    boxes, labels = [], []
    if os.path.exists(label_txt):
        with open(label_txt, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cls, xc, yc, ww, hh = map(float, parts)
                x1 = (xc - ww / 2) * img_w
                y1 = (yc - hh / 2) * img_h
                x2 = (xc + ww / 2) * img_w
                y2 = (yc + hh / 2) * img_h
                boxes.append([x1, y1, x2, y2])
                labels.append(int(cls))
    return np.array(boxes, dtype=np.float32), np.array(labels, dtype=np.int64)


def ensure_run_dir() -> str:
    """Create a unique run directory under ./runs and return its path."""
    ts = time.strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(os.path.abspath("runs"), ts)
    os.makedirs(run_dir, exist_ok=True)
    return run_dir
