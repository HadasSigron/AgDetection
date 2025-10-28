# core/datasets/masks_segmentation.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Any, Tuple, Iterable

import numpy as np
from PIL import Image

from agvision.core.datasets.base import BaseAdapter  # Adapter contract

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
_MASK_EXT = ".png"

@dataclass
class _SegSample:
    id: int
    path: str
    mask_path: str
    label: int = 0

class MaskSegmentationFolderAdapter(BaseAdapter):
    """
    Folder-based segmentation adapter that yields samples as:
      {"id": <str>, "image": np.ndarray(H,W,3), "mask": np.ndarray(H,W)}
    and provides convenience helpers used by tests.
    """

    @classmethod
    def build_from_config(cls, cfg) -> "MaskSegmentationFolderAdapter":
        root = Path(str(cfg.dataset.root)).expanduser().resolve()
        images_dir = (root / (getattr(cfg.dataset, "img_dir", None) or "images")).resolve()
        masks_dir  = (root / (getattr(cfg.dataset, "mask_dir", None) or "masks")).resolve()
        return cls(images_dir, masks_dir)

    def describe(self) -> Dict[str, Any]:
        return {"images": str(self.images_dir), "masks": str(self.masks_dir)}

    def __init__(self, images_dir: Path, masks_dir: Path) -> None:
        self.images_dir = Path(images_dir).expanduser().resolve()
        self.masks_dir = Path(masks_dir).expanduser().resolve()
        self._samples: List[_SegSample] = []
        self._build_index()

    @classmethod
    def from_folders(cls, images_dir: str, masks_dir: str) -> "MaskSegmentationFolderAdapter":
        return cls(Path(images_dir).expanduser().resolve(),
                   Path(masks_dir).expanduser().resolve())

    def __len__(self) -> int:
        return len(self._samples)

    # New: size method expected by tests
    def size(self) -> int:
        return len(self._samples)

    # Iterable: yield dicts with image/mask loaded as numpy arrays and id as string
    def __iter__(self) -> Iterator[Dict[str, Any]]:
        for s in self._samples:
            # load image and mask as numpy arrays
            img = np.array(Image.open(s.path).convert("RGB"))
            mask = np.array(Image.open(s.mask_path).convert("L"))
            yield {
                "id": s.id,
                "image": img,
                "mask": mask,
                "path": s.path,
                "mask_path": s.mask_path
            }

    # Keep iter_samples for backward compatibility (yields same structure)
    def iter_samples(self) -> Iterator[Dict[str, Any]]:
        yield from self.__iter__()

    # Dataloader helper expected by tests: yields (batch_images, batch_masks, batch_meta)
    def as_dataloader(self, batch_size: int = 1) -> Iterator[Tuple[List[np.ndarray], List[np.ndarray], List[str]]]:
        batch_imgs: List[np.ndarray] = []
        batch_masks: List[np.ndarray] = []
        batch_meta: List[str] = []
        for sample in self:
            batch_imgs.append(sample["image"])
            batch_masks.append(sample["mask"])
            batch_meta.append(sample["id"])
            if len(batch_imgs) >= batch_size:
                yield batch_imgs, batch_masks, batch_meta
                batch_imgs, batch_masks, batch_meta = [], [], []
        if batch_imgs:
            yield batch_imgs, batch_masks, batch_meta

    # infer number of classes from masks (max label + 1)
    def num_classes(self) -> int:
        max_lbl = -1
        for s in self._samples:
            mask = np.array(Image.open(s.mask_path).convert("L"))
            if mask.size == 0:
                continue
            cur_max = int(mask.max())
            if cur_max > max_lbl:
                max_lbl = cur_max
        return int(max_lbl + 1) if max_lbl >= 0 else 0

    def class_names(self) -> List[str]:
        n = self.num_classes()
        return [f"class_{i}" for i in range(n)]

    # ---------------- internals ----------------

    @staticmethod
    def _is_image(p: Path) -> bool:
        return p.is_file() and p.suffix.lower() in _IMAGE_EXTS

    def _find_mask_for(self, stem: str) -> Optional[Path]:
        cand = sorted(self.masks_dir.rglob(stem + _MASK_EXT))
        return cand[0] if cand else None

    def _build_index(self) -> None:
        if not self.images_dir.exists():
            raise FileNotFoundError(f"Images folder not found: {self.images_dir}")
        if not self.masks_dir.exists():
            raise FileNotFoundError(f"Masks folder not found: {self.masks_dir}")

        imgs = [p for p in self.images_dir.rglob("*") if self._is_image(p)]
        if not imgs:
            self._samples = []
            return

        samples: List[_SegSample] = []
        skipped = 0
        for idx, img_path in enumerate(sorted(imgs)):
            m = self._find_mask_for(img_path.stem)
            if not m:
                skipped += 1
                continue
            samples.append(_SegSample(id=idx, path=str(img_path), mask_path=str(m)))

        self._samples = samples
