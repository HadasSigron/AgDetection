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

def _read_yolo_txt(path: Path) -> List[Tuple[int, float, float, float, float]]:
    """
    Read YOLO-format labels.

    Each line:
        <class_id> <x_center> <y_center> <width> <height>
    Values are normalized to [0,1] (standard YOLO).
    """
    items: List[Tuple[int, float, float, float, float]] = []
    print(f"[DEBUG] _read_yolo_txt")
    if not path.exists():
        # debug: label file expected but missing
        # comment this out if it is too noisy
        print(f"[DEBUG] label file not found: {path}")
        return items

    with path.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f, start=1):
            raw = line
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 5:
                # malformed for detection -> debug once
                print(f"[DEBUG] bad label line in {path} (line {line_idx}): {raw!r}")
                continue
            try:
                cls_id = int(float(parts[0]))
                xc = float(parts[1])
                yc = float(parts[2])
                w = float(parts[3])
                h = float(parts[4])
            except ValueError:
                print(f"[DEBUG] value error in {path} (line {line_idx}): {raw!r}")
                continue

            items.append((cls_id, xc, yc, w, h))

    if not items:
        # file exists but nothing parsed -> important hint
        print(f"[DEBUG] no valid boxes parsed from: {path}")

    return items


def _to_xywh_abs(xc: float, yc: float, w: float, h: float, W: int, H: int):
    """
    Convert normalized YOLO (xc,yc,w,h) to COCO (x,y,w,h) in pixels.
    """
    x1 = (xc - w / 2.0) * W
    y1 = (yc - h / 2.0) * H
    bw = w * W
    bh = h * H
    return float(x1), float(y1), float(bw), float(bh)


class YoloDetectionAdapter:
    """
    Dataset adapter for YOLO-format detection datasets.

    - Reads images from: root / split / img_dir
    - Reads labels from: root / split / label_dir
    - Exposes:
        iter_samples() -> used by the runner for inference
        coco_gt()      -> used by metrics (COCOeval)
    """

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

        # Robust label_dir resolution
        raw_label_dir = getattr(ds, "label_dir", None)
        raw_ann_file = getattr(ds, "ann_file", None)

        if raw_label_dir not in (None, "", "None"):
            lbl_dir = str(raw_label_dir)
        elif raw_ann_file not in (None, "", "None"):
            # (optional) if you support a single COCO json file path
            lbl_dir = str(raw_ann_file)
        else:
            lbl_dir = "labels"

        return cls(root, split, img_dir, lbl_dir)


    # ---- API used by the runner/UI ----

    def __len__(self) -> int:
        return len(self._images)

    def describe(self) -> Dict[str, Any]:
        return {
            "images": str(self.images_dir),
            "labels": str(self.labels_dir),
            "count": len(self._images),
        }

    def split_exists(self, name: str) -> bool:
        # simple: only one split is loaded
        return name == self.split

    def image_count(self, split: str = "val") -> int:
        return len(self._images)

    def iter_samples(self, split: str = "val") -> Iterable[Dict[str, Any]]:
        # the runner only needs paths
        for img_id in self._ids:
            yield {"id": img_id, "path": str(self._id2path[img_id])}

    def image_ids(self) -> List[int]:
        return list(self._ids)

    # ---- Build COCO GT for metrics ----

    def coco_gt(self):
        if COCO is None:
            raise RuntimeError("pycocotools not installed")
        if self._coco is not None:
            return self._coco

        images: List[Dict[str, Any]] = []
        annotations: List[Dict[str, Any]] = []
        categories: List[Dict[str, Any]] = []
        seen_classes = set()
        ann_id = 1

        for img_id in self._ids:
            img_path = self._id2path[img_id]

            if Image is not None:
                with Image.open(img_path) as im:
                    W, H = im.size
            else:
                W, H = 640, 640

            images.append(
                {
                    "id": img_id,
                    "file_name": img_path.name,
                    "width": W,
                    "height": H,
                }
            )

            lbl_path = self.labels_dir / (img_path.stem + ".txt")
            for cls_id, xc, yc, w, h in _read_yolo_txt(lbl_path):
                x, y, bw, bh = _to_xywh_abs(xc, yc, w, h, W, H)
                annotations.append(
                    {
                        "id": ann_id,
                        "image_id": img_id,
                        "category_id": int(cls_id),
                        "bbox": [x, y, bw, bh],
                        "area": float(bw * bh),
                        "iscrowd": 0,
                    }
                )
                seen_classes.add(int(cls_id))
                ann_id += 1

        for cid in sorted(seen_classes):
            categories.append({"id": cid, "name": str(cid)})

        print("[DEBUG] coco_gt images:", len(images))
        print("[DEBUG] coco_gt annotations:", len(annotations))
        print("[DEBUG] coco_gt categories:", len(categories))

        coco_dict = {
            "images": images,
            "annotations": annotations,
            "categories": categories,
        }

        c = COCO()
        c.dataset = coco_dict
        c.createIndex()
        self._coco = c
        return c
