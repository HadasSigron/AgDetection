from __future__ import annotations
from pathlib import Path
import pytest
from PIL import Image
import torch

@pytest.fixture
def tmp_dataset(tmp_path: Path) -> Path:
    """
    Create a tiny labeled folder dataset:
        root/
          class_a/img_0.png, img_1.png
          class_b/img_2.png
    """
    root = tmp_path / "data"
    (root / "class_a").mkdir(parents=True)
    (root / "class_b").mkdir(parents=True)

    def _mkimg(path: Path, color=(128, 200, 80)):
        img = Image.new("RGB", (64, 64), color)
        img.save(path)

    _mkimg(root / "class_a" / "img_0.png", (255, 0, 0))
    _mkimg(root / "class_a" / "img_1.png", (0, 255, 0))
    _mkimg(root / "class_b" / "img_2.png", (0, 0, 255))
    return root

@pytest.fixture
def cpu_device() -> str:
    """Force CPU in tests to avoid GPU dependencies."""
    return "cpu"

@pytest.fixture
def logits_pair() -> tuple[torch.Tensor, torch.Tensor]:
    """
    Two deterministic logits tensors for testing TTA averaging:
      - batch of 2 samples, 3 classes.
    """
    a = torch.tensor([[2.0, 1.0, 0.0],
                      [0.1, 0.2, 3.0]], dtype=torch.float32)
    b = torch.tensor([[1.0, 2.0, 0.0],
                      [0.2, 0.1, 3.0]], dtype=torch.float32)
    return a, b
