# agvision/core/datasets/factory.py
from __future__ import annotations
from typing import Any
from pathlib import Path

from agvision.core.config.schema import AppConfig

# Use your existing, already-working adapters (no extra layers):
from agvision.core.datasets.classification_folder import ClassificationFolder
from agvision.core.datasets.coco_detection import COCODetectionAdapter
from agvision.core.datasets.masks_segmentation import MaskSegmentationFolderAdapter


def build_dataset_adapter(cfg: AppConfig) -> Any:
    """
    Minimal dataset factory.
    Maps `cfg.dataset.kind` to a concrete adapter with just the required args.
    Supported kinds here:
      - classification_folder
      - coco_detection
      - masks_segmentation

    Keep it tiny and opinionated to avoid complexity.
    """
    kind = str(cfg.dataset.kind).lower()

    # --- Classification (ImageFolder-like) ---
    if kind in {"classification", "classification_folder"}:
        # Expect: cfg.dataset.root points to the folder holding class subfolders.
        return ClassificationFolder(root_dir=str(cfg.dataset.root))

    # --- Detection (COCO) ---
    if kind in {"coco", "coco_detection"}:
        # Expect: cfg.dataset.ann_file points to instances*.json
        ann_file = getattr(cfg.dataset, "ann_file", None)
        if not ann_file:
            raise ValueError("For 'coco_detection', please provide dataset.ann_file (instances*.json).")
        # Prefer explicit img_dir; otherwise fall back to root (common layout: root contains images)
        img_dir = getattr(cfg.dataset, "img_dir", None)
        images_dir = Path(img_dir) if img_dir else Path(cfg.dataset.root)
        return COCODetectionAdapter(images_dir=str(images_dir), annotations_json=str(ann_file))

    # --- Segmentation (images + masks folders) ---
    if kind in {"masks", "masks_segmentation", "segmentation"}:
        # Prefer explicit img_dir/mask_dir; otherwise fall back to root/images and root/masks.
        img_dir = getattr(cfg.dataset, "img_dir", None)
        mask_dir = getattr(cfg.dataset, "mask_dir", None)
        images_dir = Path(img_dir) if img_dir else Path(cfg.dataset.root) / "images"
        masks_dir = Path(mask_dir) if mask_dir else Path(cfg.dataset.root) / "masks"
        return MaskSegmentationFolderAdapter.from_folders(str(images_dir), str(masks_dir))

    # Not supported in the minimal factory (keep it simple):
    raise ValueError(f"Unsupported dataset kind: {cfg.dataset.kind!r}. "
                     f"Use one of: classification_folder, coco_detection, masks_segmentation.")
