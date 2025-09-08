"""COCO detection adapter (use pycocotools) (placeholder)."""
from __future__ import annotations
from typing import Dict, Any, Iterable, List
from pathlib import Path

class COCODetectionAdapter:
    """Adapter for COCO-format detection datasets."""
    def __init__(self, images_dir: str, annotations_json: str):
        self.images_dir = Path(images_dir)
        from pycocotools.coco import COCO  # lazy import
        self._coco = COCO(str(annotations_json))

    def iter_images(self) -> Iterable[Dict[str, Any]]:
        for img in self._coco.dataset.get("images", []):
            yield {
                "id": int(img["id"]),
                "path": str(self.images_dir / img["file_name"]),
                "size": (int(img.get("width", 0)), int(img.get("height", 0))),
            }

    def coco_gt(self):
        return self._coco

    def image_ids(self) -> List[int]:
        return [int(x["id"]) for x in self._coco.dataset.get("images", [])]
