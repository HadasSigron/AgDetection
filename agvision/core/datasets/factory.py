# agvision/core/datasets/factory.py
from __future__ import annotations
from typing import Any
from pathlib import Path

# Be tolerant if schema import path changes
try:
    from core.config.schema import AppConfig
except Exception:  # pragma: no cover
    AppConfig = Any  # type: ignore

# Use your existing adapters
from core.datasets.classification_folder import ClassificationFolder
from core.datasets.coco_detection import COCODetectionAdapter
from core.datasets.masks_segmentation import MaskSegmentationFolderAdapter


def _normalize_kind(kind_obj: Any) -> str:
    """
    Normalize dataset kind (enum or string) into a lowercase string.
    Examples:
      DatasetKind.masks_segmentation -> "masks_segmentation"
      "COCO_Detection"               -> "coco_detection"
    """
    # Enum-like (has .value)
    if hasattr(kind_obj, "value"):
        return str(kind_obj.value).strip().lower()
    s = str(kind_obj).strip().lower()
    # Defensive: if someone passed "datasetkind.xxx", strip the prefix
    if s.startswith("datasetkind."):
        s = s.split(".", 1)[1]
    return s


def _resolve_under_root(root: Path, maybe_path: Any | None, default_rel: str | None = None) -> Path:
    """
    Resolve a path with respect to dataset.root:
      - If maybe_path is absolute -> return as-is.
      - If maybe_path is relative -> root / maybe_path.
      - If maybe_path is None and default_rel is provided -> root / default_rel.
    """
    if maybe_path is None:
        if default_rel is None:
            raise ValueError("Path is missing and no default was provided.")
        return root / default_rel
    p = Path(str(maybe_path))
    return p if p.is_absolute() else (root / p)


def build_dataset_adapter(cfg: AppConfig) -> Any:
    """
    Minimal dataset factory.
    Maps cfg.dataset.kind to a concrete adapter and resolves paths correctly
    (handling both enum kinds and relative subpaths under dataset.root).

    Supported kinds:
      - classification_folder
      - coco_detection
      - masks_segmentation
    """
    kind = _normalize_kind(getattr(cfg.dataset, "kind", ""))
    root = Path(str(getattr(cfg.dataset, "root", ""))).expanduser().resolve()

    if not root.exists():
        # It's better to fail fast with a useful message
        raise FileNotFoundError(f"dataset.root not found: {root}")

    # --- Classification (ImageFolder-like) ---
    if kind in {"classification", "classification_folder"}:
        # Expect: root contains subfolders per class
        return ClassificationFolder(root_dir=str(root))

    # --- Detection (COCO) ---
    if kind in {"coco", "coco_detection"}:
        ann_file = getattr(cfg.dataset, "ann_file", None)
        if not ann_file:
            raise ValueError("For 'coco_detection', please provide dataset.ann_file (instances*.json).")
        img_dir = getattr(cfg.dataset, "img_dir", None)

        ann_path = _resolve_under_root(root, ann_file)
        images_dir = _resolve_under_root(root, img_dir, default_rel="images")

        return COCODetectionAdapter(images_dir=str(images_dir), annotations_json=str(ann_path))

    # --- Segmentation (images + masks folders) ---
    if kind in {"masks", "masks_segmentation", "segmentation"}:
        img_dir = getattr(cfg.dataset, "img_dir", None)
        mask_dir = getattr(cfg.dataset, "mask_dir", None)

        images_dir = _resolve_under_root(root, img_dir, default_rel="images")
        masks_dir = _resolve_under_root(root, mask_dir, default_rel="masks")

        return MaskSegmentationFolderAdapter.from_folders(str(images_dir), str(masks_dir))

    # Not supported in the minimal factory (keep it simple):
    raise ValueError(
        f"Unsupported dataset kind: {getattr(cfg.dataset, 'kind', kind)!r}. "
        "Use one of: classification_folder, coco_detection, masks_segmentation."
    )
