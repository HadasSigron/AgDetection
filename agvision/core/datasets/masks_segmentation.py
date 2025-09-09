from __future__ import annotations
from typing import Iterable, Dict, Any, List, Tuple, Generator, Optional
from pathlib import Path
from PIL import Image
import numpy as np
import os

def _load_image_as_uint8(path: Path) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    arr = np.asarray(im, dtype=np.uint8)
    return arr

def _load_mask_as_uint8(path: Path) -> np.ndarray:
    # open as grayscale (single channel) and return ints
    m = Image.open(path).convert("L")
    arr = np.asarray(m, dtype=np.uint8)
    return arr

class MaskSegmentationFolderAdapter:
    """
    Adapter for datasets organized as two folders:
      images_dir/  -> .jpg/.png RGB images
      masks_dir/   -> .png single-channel masks with same filenames (or with suffix)

    Usage:
      adapter = MaskSegmentationFolderAdapter.from_folders(images_dir, masks_dir)
      for item in adapter:  # items are dicts with keys 'id','image','mask'
          ...
      # or:
      dataloader = adapter.as_dataloader(batch_size=4)
      for batch_images, batch_masks, batch_meta in dataloader:
          ...
    """
    def __init__(self, pairs: List[Tuple[Path, Path]]):
        self.pairs = pairs

    @classmethod
    def from_folders(cls, images_dir: str | Path, masks_dir: str | Path, 
                     image_exts: Optional[List[str]] = None) -> "MaskSegmentationFolderAdapter":
        images_dir = Path(images_dir)
        masks_dir = Path(masks_dir)
        if image_exts is None:
            image_exts = [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"]

        imgs = []
        for p in images_dir.iterdir():
            if p.suffix.lower() in image_exts and p.is_file():
                imgs.append(p)
        imgs.sort()

        pairs = []
        for img_p in imgs:
            base = img_p.stem
            # try same-stem mask with common mask extensions
            found = None
            for ext in [".png", ".bmp", ".tif", ".tiff"]:
                cand = masks_dir / (base + ext)
                if cand.exists():
                    found = cand
                    break
            if found is None:
                # try exact filename match
                cand = masks_dir / img_p.name
                if cand.exists():
                    found = cand
            if found is None:
                # skip images without mask
                continue
            pairs.append((img_p, found))
        return cls(pairs)

    def __iter__(self) -> Iterable[Dict[str, Any]]:
        for img_p, mask_p in self.pairs:
            img = _load_image_as_uint8(img_p)
            mask = _load_mask_as_uint8(mask_p)
            yield {"id": img_p.stem, "image": img, "mask": mask}

    def size(self) -> int:
        return len(self.pairs)

    def class_names(self) -> List[str]:
        # best-effort: infer classes from masks (expensive); here return placeholders
        # UI/registry should override if a labelmap is available.
        return [f"class_{i}" for i in range(self._infer_num_classes())]

    def num_classes(self) -> int:
        return self._infer_num_classes()

    def _infer_num_classes(self) -> int:
        # quick heuristic: scan masks until we find max label
        maxc = 0
        for _, mask_p in self.pairs:
            m = _load_mask_as_uint8(mask_p)
            if m.size == 0:
                continue
            maxc = max(maxc, int(m.max()))
        return maxc + 1 if maxc >= 0 else 1

    def as_dataloader(self, batch_size: int = 4) -> Generator[Tuple[List[np.ndarray], List[np.ndarray], List[Any]], None, None]:
        """
        Yields tuples: (batch_images, batch_masks, batch_meta)
        where batch_images: List[np.ndarray HxWxC uint8]
              batch_masks:  List[np.ndarray HxW uint8/int]
              batch_meta:   List[ids] or dicts
        """
        batch_imgs: List[np.ndarray] = []
        batch_masks: List[np.ndarray] = []
        batch_meta: List[Any] = []
        for img_p, mask_p in self.pairs:
            img = _load_image_as_uint8(img_p)
            mask = _load_mask_as_uint8(mask_p)
            batch_imgs.append(img)
            batch_masks.append(mask)
            batch_meta.append(img_p.stem)
            if len(batch_imgs) >= batch_size:
                yield batch_imgs, batch_masks, batch_meta
                batch_imgs, batch_masks, batch_meta = [], [], []
        if batch_imgs:
            yield batch_imgs, batch_masks, batch_meta
