from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

try:
    from PIL import Image
except Exception:
    Image = None

try:
    from pycocotools.coco import COCO
except Exception:
    COCO = None


def _read_yolo_txt(path: Path):
    if not path.exists():
        return []
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        x, y, w, h = map(float, parts[1:5])
        items.append((cls_id, x, y, w, h))
    return items


def _to_xywh_abs(xc, yc, w, h, W, H):
    x1 = (xc - w / 2) * W
    y1 = (yc - h / 2) * H
    return float(x1), float(y1), float(w * W), float(h * H)


class YoloDetectionAdapter:
    def __init__(self, root: Path, split: str, img_dir: str, lbl_dir: str):
        self.root = root
        self.split = split
        self.images_dir = root / split / img_dir
        self.labels_dir = root / split / lbl_dir

        exts = (".jpg", ".jpeg", ".png", ".bmp", ".png", ".webp")
        self._images: List[Path] = sorted(
            [p for p in self.images_dir.rglob("*") if p.suffix.lower() in exts]
        )
        self._ids = list(range(1, len(self._images) + 1))
        self._id2path = {i: p for i, p in zip(self._ids, self._images)}
        self._coco = None

    @classmethod
    def from_config(cls, cfg) -> "YoloDetectionAdapter":
        ds = cfg.dataset
        root = Path(str(ds.root)).expanduser().resolve()
        split = str(getattr(ds, "split", "train"))
        img_dir = str(getattr(ds, "img_dir", "images"))
        lbl_dir = str(getattr(ds, "ann_file", "labels"))
        return cls(root, split, img_dir, lbl_dir)

    # ----- API שה-UI שלך מצפה לו -----

    def __len__(self) -> int:
        return len(self._images)

    def describe(self) -> Dict[str, Any]:
        return {
            "images": str(self.images_dir),
            "labels": str(self.labels_dir),
            "count": len(self._images),
        }

    def split_exists(self, name: str) -> bool:
        return True

    def image_count(self, split: str = "val") -> int:
        return len(self._images)

    def iter_samples(self, split: str = "val") -> Iterable[Dict[str, Any]]:
        for img_id in self._ids:
            yield {"id": img_id, "path": str(self._id2path[img_id])}

    def image_ids(self) -> List[int]:
        return list(self._ids)

    # ----- אופציונלי: לבניית coco_gt למטריקות -----
    def coco_gt(self):
        if COCO is None:
            raise RuntimeError("pycocotools not installed")
        if self._coco is not None:
            return self._coco

        images, annotations, categories = [], [], []
        seen = set()
        ann_id = 1
        for img_id in self._ids:
            img_path = self._id2path[img_id]
            if Image is not None:
                with Image.open(img_path) as im:
                    W, H = im.size
            else:
                W, H = 640, 640

            images.append({
                "id": img_id,
                "file_name": img_path.name,
                "width": W,
                "height": H,
            })

            lbl_path = self.labels_dir / (img_path.stem + ".txt")
            for (cls_id, xc, yc, w, h) in _read_yolo_txt(lbl_path):
                x, y, bw, bh = _to_xywh_abs(xc, yc, w, h, W, H)
                annotations.append({
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": int(cls_id),
                    "bbox": [x, y, bw, bh],
                    "area": bw * bh,
                    "iscrowd": 0,
                })
                seen.add(int(cls_id))
                ann_id += 1

        for cid in sorted(seen):
            categories.append({"id": cid, "name": str(cid)})

        coco_dict = {"images": images, "annotations": annotations, "categories": categories}
        c = COCO()
        c.dataset = coco_dict
        c.createIndex()
        self._coco = c
        return c
