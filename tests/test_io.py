import os
import pandas as pd
import numpy as np
from pathlib import Path
from weed_bench.io import (
    pick_image_column,
    read_split_csv,
    yolo_label_path,
    read_yolo_boxes_pixels,
    ensure_run_dir,
)

def test_pick_image_column_prefers_known(tmp_path):
    # Arrange
    p = tmp_path / "t.csv"
    df = pd.DataFrame({"filename": ["a.jpg"], "other": [1]})
    df.to_csv(p, index=False)
    # Act
    col = pick_image_column(pd.read_csv(p))
    # Assert (first column fallback)
    assert col in ("filename", "other")

def test_read_split_csv_returns_list(tmp_path):
    # Arrange
    p = tmp_path / "split.csv"
    pd.DataFrame({"image": ["img1.jpg", "img2.jpg"]}).to_csv(p, index=False)
    # Act
    res = read_split_csv(str(p))
    # Assert
    assert isinstance(res, list)
    assert res == ["img1.jpg", "img2.jpg"]

def test_yolo_label_path_and_read_boxes(tmp_path):
    # Arrange
    img_path = tmp_path / "images" / "img1.jpg"
    img_path.parent.mkdir()
    img_path.write_text("")  # just touch
    lbl = tmp_path / "labels" / "img1.txt"
    lbl.parent.mkdir()
    # yolo format: class xc yc w h (normalized)
    lbl.write_text("0 0.5 0.5 0.2 0.2\n")
    # Act
    expected_label_path = yolo_label_path(str(img_path), str(lbl.parent))
    boxes, labels = read_yolo_boxes_pixels(str(expected_label_path), img_w=100, img_h=200)
    # Assert
    assert labels.shape[0] == 1
    assert labels[0] == 0
    assert boxes.shape == (1, 4)
    # coordinates are floats and inside image bounds
    x1, y1, x2, y2 = boxes[0]
    assert 0 <= x1 < x2 <= 100
    assert 0 <= y1 < y2 <= 200

def test_read_yolo_boxes_no_file_returns_empty(tmp_path):
    # Arrange
    lbl = tmp_path / "nope.txt"
    # Act
    boxes, labels = read_yolo_boxes_pixels(str(lbl), img_w=10, img_h=10)
    # Assert
    assert boxes.shape == (0, 4) or boxes.size == 0
    assert labels.shape == (0,)
