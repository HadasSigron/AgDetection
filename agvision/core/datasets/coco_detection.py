from __future__ import annotations
from pathlib import Path
from typing import Dict, Any, List, Iterator, Optional
from pycocotools.coco import COCO
from agvision.core.datasets.base import BaseAdapter

class COCODetectionAdapter(BaseAdapter):
    """
    COCO Detection dataset adapter.

    Contract (used by EvalWorker/Runner):
      - class_names() -> list[str]
      - num_classes() -> int
      - split_exists(name: str) -> bool
      - iter_samples(split: str = "val") -> Iterator[dict]
      - image_count(split: str = "val") -> int
      - describe() -> dict[str, any]
    """

    def __init__(self, images_dir: Path, ann_path: Path):
        self.images_dir = Path(images_dir).expanduser().resolve()
        self.ann_path = Path(ann_path).expanduser().resolve()
        self.coco = COCO(str(self.ann_path))

        # Pre-compute only ids that actually exist on disk
        ids: List[int] = []
        for im in self.coco.loadImgs(self.coco.getImgIds()):
            p = self.images_dir / im["file_name"]
            if p.exists():
                ids.append(int(im["id"]))
        self._ids = ids

        # Cache class names (sorted by category id)
        self._cats = {int(c["id"]): str(c["name"]) for c in self.coco.loadCats(self.coco.getCatIds())}

    # ---- Factory method (expected by factory.register_dataset) ----
    @classmethod
    def from_config(cls, cfg) -> "COCODetectionAdapter":
        """
        Build adapter from typed AppConfig.
        NOTE: Our factory expects a 'from_config' method (not 'build_from_config').
        """
        root = Path(str(cfg.dataset.root)).expanduser().resolve()
        images_dir = (root / (getattr(cfg.dataset, "img_dir", None) or "images")).resolve()

        ann_key = getattr(cfg.dataset, "ann_file", None) or getattr(cfg.dataset, "annotations", None)
        if not ann_key:
            raise ValueError("COCO requires dataset.ann_file (instances JSON).")

        ann_path = Path(ann_key)
        if not ann_path.is_absolute():
            ann_path = (root / ann_key).resolve()

        return cls(images_dir, ann_path)

    # Backward alias if something elsewhere still imports build_from_config
    build_from_config = from_config

    # ---------- Adapter API ----------
    def describe(self) -> Dict[str, Any]:
        return {"images": str(self.images_dir), "ann": str(self.ann_path)}

    def class_names(self) -> list[str]:
        # Return class names ordered by category id
        return [self._cats[k] for k in sorted(self._cats.keys())] if self._cats else []

    def num_classes(self) -> int:
        return len(self._cats)

    def split_exists(self, name: str) -> bool:
        # COCO here is provided as a single split (we ignore 'name')
        return True

    def image_count(self, split: str = "val") -> int:
        """EvalWorker uses this; return the number of valid images."""
        return len(self._ids)

    def __len__(self) -> int:
        # Kept for general Python semantics
        return len(self._ids)

    def iter_samples(self, split: str = "val") -> Iterator[Dict[str, Any]]:
        """
        Yield normalized samples:
          {"id": int, "path": str, "width": int|None, "height": int|None}
        """
        if not self._ids:
            return
        for img_id in self._ids:
            im = self.coco.loadImgs([img_id])[0]
            path = self.images_dir / im["file_name"]
            yield {
                "id": int(img_id),
                "path": str(path),
                "width": int(im["width"]) if "width" in im else None,
                "height": int(im["height"]) if "height" in im else None,
            }

    def image_ids(self) -> List[int]:
        return list(self._ids)

    def __getitem__(self, idx: int):
        img_id = self._ids[idx]
        im = self.coco.loadImgs([img_id])[0]
        p = self.images_dir / im["file_name"]
        anns = self.coco.loadAnns(self.coco.getAnnIds(imgIds=[img_id]))
        return p, anns, im

    def coco_gt(self):
        """Compatibility shim for metrics code: return the ground-truth COCO object."""
        return self.coco
