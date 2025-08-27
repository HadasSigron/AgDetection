from pathlib import Path
from PIL import Image
import numpy as np

import io_utils

def _write_png(path: Path, array: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)

def test_collect_pairs_and_limit(tmp_path):
    images_dir = tmp_path / "images"
    masks_dir = tmp_path / "annotations"
    images_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    # 3 תמונות + 3 מסכות בפורמט: 001_image.png <-> 001_annotation.png
    for i in (1, 2, 3):
        img = np.zeros((8, 8, 3), dtype=np.uint8)
        img[..., 1] = i
        _write_png(images_dir / f"{i:03d}_image.png", img)

        msk = np.zeros((8, 8), dtype=np.uint8)
        msk[2:6, 2:6] = 255
        _write_png(masks_dir / f"{i:03d}_annotation.png", msk)

    pairs_all = io_utils.collect_pairs(str(images_dir), str(masks_dir), limit=None)
    assert len(pairs_all) == 3
    assert all(isinstance(p[0], str) and isinstance(p[1], str) for p in pairs_all)

    pairs_lim = io_utils.collect_pairs(str(images_dir), str(masks_dir), limit=2)
    assert len(pairs_lim) == 2

def test_load_image_and_mask_and_save_roundtrip(tmp_path):
    img_path = tmp_path / "im.png"
    mask_path = tmp_path / "mask.png"
    out_mask_path = tmp_path / "mask_out.png"

    # תמונה RGB מזויפת
    img = np.zeros((10, 12, 3), dtype=np.uint8)
    img[..., 0] = 10; img[..., 1] = 20; img[..., 2] = 30
    _write_png(img_path, img)

    # מסכה בינארית 0/255
    m = np.zeros((10, 12), dtype=np.uint8)
    m[3:7, 4:9] = 255
    _write_png(mask_path, m)

    # קריאה
    img_loaded = io_utils.load_image_rgb(str(img_path))
    assert img_loaded.shape == (10, 12, 3)
    assert img_loaded.dtype == np.uint8

    mask_bool = io_utils.load_mask_bool(str(mask_path))
    assert mask_bool.dtype == bool
    assert mask_bool.shape == (10, 12)
    assert mask_bool.sum() == 4 * 5  # 20 True-ים

    # שמירה -> טעינה חוזרת
    io_utils.save_mask_png(str(out_mask_path), mask_bool)  # שימי לב: הסדר הוא (path, mask)
    m2 = np.array(Image.open(out_mask_path))
    assert set(np.unique(m2)).issubset({0, 255})

    mask_bool2 = io_utils.load_mask_bool(str(out_mask_path))
    assert np.array_equal(mask_bool, mask_bool2)
