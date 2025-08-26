# dataset_adapter.py
# ~~~~~~~~~~~~~~~~~~~
#
# COCO adapter with pre-load normalization:
# - Accepts non-standard keys like "filename"/"path" and converts them to "file_name"
# - Writes a temporary normalized JSON if needed before creating the COCO object

from __future__ import annotations

import os
import json
import tempfile
from typing import Iterator, Tuple, List, Dict, Any

try:
    from pycocotools.coco import COCO  # type: ignore
except ImportError:
    COCO = None


class COCOAdapter:
    """Adapter for datasets in COCO format.

    Parameters
    ----------
    images_dir : str
        Directory containing image files referenced in the annotation file.
    annotations_file : str
        Path to a JSON file in COCO format. Must contain "images" and "annotations".
    """

    def __init__(self, images_dir: str, annotations_file: str) -> None:
        if COCO is None:
            raise ImportError(
                "pycocotools is required to use COCOAdapter. Install it with `pip install pycocotools` "
                "or on Windows `pip install pycocotools-windows`."
            )

        self.images_dir = images_dir

        # Normalize before loading into COCO (so that COCO sees standard "file_name")
        with open(annotations_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        if "images" not in data or "annotations" not in data:
            raise ValueError("annotations.json must contain 'images' and 'annotations' arrays")

        changed = False
        norm_images: List[Dict[str, Any]] = []
        for img in data["images"]:
            fn = (
                img.get("file_name")
                or img.get("filename")
                or os.path.basename((img.get("path") or img.get("image_path") or "").strip())
            )
            if not fn:
                raise KeyError(f"Missing file_name/filename/path for image id={img.get('id')}")
            if img.get("file_name") != fn:
                changed = True
            img2 = dict(img)
            img2["file_name"] = fn
            norm_images.append(img2)

        if changed:
            data["images"] = norm_images
            tmp = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
            json.dump(data, tmp, ensure_ascii=False)
            tmp.close()
            self._tmp_json = tmp.name
            ann_for_coco = self._tmp_json
        else:
            self._tmp_json = None
            ann_for_coco = annotations_file

        self.coco = COCO(ann_for_coco)
        self.img_ids = list(self.coco.imgs.keys())

    def __del__(self):
        # Cleanup temp file if we created one
        if getattr(self, "_tmp_json", None):
            try:
                os.remove(self._tmp_json)  # type: ignore[arg-type]
            except Exception:
                pass

    def __len__(self) -> int:
        return len(self.img_ids)

    def iter_items(self) -> Iterator[Tuple[str, List[Dict[str, Any]]]]:
        """Yield (absolute_image_path, annotations_for_that_image) for each item."""
        for img_id in self.img_ids:
            img_info = self.coco.imgs[img_id]  # guaranteed to have "file_name"
            file_name = img_info["file_name"]
            img_path = os.path.join(self.images_dir, file_name)

            ann_ids = self.coco.getAnnIds(imgIds=[img_id])
            anns = self.coco.loadAnns(ann_ids)
            yield img_path, anns
