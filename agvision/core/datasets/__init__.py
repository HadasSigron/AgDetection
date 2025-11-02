# core/datasets/__init__.py
"""
Datasets package init:
- Central place to self-register dataset adapters into the factory registry.
- Keep this file minimal and robust — any failure here prevents the app from seeing adapters.
"""

from __future__ import annotations
from pathlib import Path
from typing import Any

from agvision.core.datasets.factory import register_dataset

# --- Import adapters (inside try/except to avoid hard crashes for optional backends) ---

# COCO detection (optional)
try:
    from agvision.core.datasets.coco_detection import COCODetectionAdapter
    register_dataset("coco_detection", COCODetectionAdapter.from_config)
    register_dataset("coco",            COCODetectionAdapter.from_config)  # alias
except Exception:
    pass

# Masks / segmentation (optional)
try:
    from agvision.core.datasets.masks_segmentation import MaskSegmentationFolderAdapter

    def _build_masks_segmentation(cfg: Any) -> MaskSegmentationFolderAdapter:
        """
        Build the folder-based masks segmentation adapter.

        Supports multiple field names for backward compatibility:
        - images dir: dataset.img_dir or dataset.images_dir
        - masks dir:  dataset.mask_dir or dataset.masks_dir or dataset.ann   (legacy)
        All paths are resolved relative to dataset.root unless absolute.
        """
        ds = cfg.dataset
        root = Path(str(ds.root)).expanduser().resolve()

        img_dir  = getattr(ds, "img_dir", None) or getattr(ds, "images_dir", None)
        mask_dir = (
            getattr(ds, "mask_dir", None)
            or getattr(ds, "masks_dir", None)
            or getattr(ds, "ann", None)   # <— THIS enables your 'ann: masks'
        )

        if not img_dir or not mask_dir:
            raise ValueError("Segmentation dataset requires 'img_dir' and 'mask_dir/ann'.")

        images_path = (root / img_dir)  if not Path(str(img_dir)).is_absolute()  else Path(str(img_dir))
        masks_path  = (root / mask_dir) if not Path(str(mask_dir)).is_absolute() else Path(str(mask_dir))

        # Prefer a clear constructor; fall back to from_config if needed.
        if hasattr(MaskSegmentationFolderAdapter, "from_folders"):
            return MaskSegmentationFolderAdapter.from_folders(str(images_path), str(masks_path))
        return MaskSegmentationFolderAdapter.from_config({
            "root": str(root),
            "img_dir": str(images_path),
            "mask_dir": str(masks_path),
        })

    # Register the builder (instead of .from_config) + a couple of aliases
    register_dataset("masks_segmentation", _build_masks_segmentation)
    register_dataset("segmentation",       _build_masks_segmentation)  # alias
    register_dataset("masks",              _build_masks_segmentation)  # alias

except Exception:
    pass

# Classification (required)
try:
    from agvision.core.datasets.classification_folder import ClassificationFolderAdapter
    register_dataset("classification_folder", ClassificationFolderAdapter.from_config)
    register_dataset("classification",        ClassificationFolderAdapter.from_config)   # alias
    register_dataset("imagefolder",           ClassificationFolderAdapter.from_config)   # alias
except Exception:
    pass


# YOLO detection (new)
try:
    from agvision.core.datasets.yolo_detection import YoloDetectionAdapter
    register_dataset("yolo_detection", YoloDetectionAdapter.from_config)
except Exception:
    pass
