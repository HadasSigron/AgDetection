# tests/conftest.py
from pathlib import Path
import numpy as np
from PIL import Image
import pytest
# tests/conftest.py
import os, sys

# Ensure weed_branch root is on sys.path
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


@pytest.fixture
def tmp_dataset(tmp_path: Path):
    """Creates a dummy dataset: 3 RGB images + 3 binary PNG masks."""
    images = tmp_path / "images"
    annots = tmp_path / "annotations"
    images.mkdir(parents=True, exist_ok=True)
    annots.mkdir(parents=True, exist_ok=True)

    # Create 3 images of size 64x64: a white square on black, at different positions in each image
    for i in range(1, 4):
        # Image
        arr = np.zeros((64, 64, 3), dtype=np.uint8)
        arr[8*i:8*i+16, 8*i:8*i+16, :] = 255
        Image.fromarray(arr).save(images / f"{i:03d}_image.png")

        # Corresponding binary mask: 255 in the square region
        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[8*i:8*i+16, 8*i:8*i+16] = 255
        Image.fromarray(mask).save(annots / f"{i:03d}_annotation.png")

    return {"images": images, "annotations": annots}
