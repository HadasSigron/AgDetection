from __future__ import annotations
import os, json, argparse
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional
import cv2  # pip install opencv-python

IMG_EXTS = {".jpg", ".jpeg", ".png"}

def load_image_sizes(images_dir: Path) -> Dict[str, Tuple[int,int]]:
    sizes = {}
    for p in images_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            img = cv2.imread(str(p))
            if img is not None:
                h, w = img.shape[:2]
                sizes[p.name] = (w, h)
    return sizes

def norm(x: str) -> str:
    return os.path.basename(x).strip()

def parse_bbox(obj: Any) -> Optional[List[float]]:
    if obj is None: return None
    if isinstance(obj, (list, tuple)) and len(obj) >= 4:
        try:
            x,y,w,h = (float(obj[0]), float(obj[1]), float(obj[2]), float(obj[3]))
            return [x,y,max(0.0,w),max(0.0,h)]
        except: return None
    if isinstance(obj, dict):
        low = {k.lower(): k for k in obj.keys()}
        def g(k, default=None):
            kk = low.get(k)
            return obj.get(kk, default) if kk else default
        if "bbox" in low:
            return parse_bbox(obj[low["bbox"]])
        if all(k in low for k in ("x","y","w","h")):
            return [float(g("x")), float(g("y")), float(g("w")), float(g("h"))]
        if all(k in low for k in ("xmin","ymin","xmax","ymax")):
            x1,y1,x2,y2 = float(g("xmin")),float(g("ymin")),float(g("xmax")),float(g("ymax"))
            return [x1,y1,max(0.0,x2-x1),max(0.0,y2-y1)]
        if all(k in low for k in ("x1","y1","x2","y2")):
            x1,y1,x2,y2 = float(g("x1")),float(g("y1")),float(g("x2")),float(g("y2"))
            return [x1,y1,max(0.0,x2-x1),max(0.0,y2-y1)]
    return None

def dig(s: str) -> str:
    """החזרת הספרות בלבד (למצבים ש-ground_truth משתמש במזהים כמו '000123')."""
    return "".join(ch for ch in s if ch.isdigit())

def build_alias_map(mapping: Any, image_names: set) -> Dict[str, str]:
    """נחלץ כל זוג (מפתח→שם קובץ אמיתי) שנוכל למצוא בתוך mapping.json."""
    alias: Dict[str,str] = {}
    def try_add(k, v):
        k = str(k); v = str(v)
        vk = norm(v)
        if vk in image_names:
            alias[norm(k)] = vk
            alias[k] = vk
        # לפעמים ההיפך: k עצמו הוא שם הקובץ
        kk = norm(k)
        if kk in image_names:
            alias[norm(v)] = kk
            alias[v] = kk

        # גיבוי: מפת ספרות בלבד (למזהים “000001”)
        kd = dig(k)
        if kd and any(n.startswith(kd) for n in image_names):
            match = next((n for n in image_names if n.startswith(kd)), None)
            if match:
                alias[k] = match
                alias[kk] = match

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if isinstance(v, (dict,list)):
                    walk(v)
                else:
                    try_add(k, v)
        elif isinstance(o, list):
            for it in o: walk(it)
    walk(mapping)
    return alias

def extract_items_from_gt(gt: Any) -> List[Tuple[str, List[Any]]]:
    """החזרת [(image_ref, [objects...]), ...] ממבנים נפוצים של ground_truth."""
    items: List[Tuple[str,List[Any]]] = []
    if isinstance(gt, dict):
        # dict: {"file_or_id": [obj,...], ...}
        for k, v in gt.items():
            if isinstance(v, list):
                items.append((str(k), v))
    elif isinstance(gt, list):
        # list של רשומות: צריך לקבץ לפי file_name / image / id / image_id
        groups: Dict[str,List[Any]] = {}
        for row in gt:
            if not isinstance(row, dict): continue
            low = {k.lower(): k for k in row.keys()}
            fn = row.get(low.get("file_name") or low.get("filename") or low.get("image") or low.get("name") or "", "")
            if not fn:
                # ייתכן שיש רק מזהה מספרי
                ident = row.get(low.get("image_id") or low.get("id") or "", "")
                if ident != "":
                    fn = str(ident)
            if not fn: continue
            groups.setdefault(str(fn), []).append(row)
        items = list(groups.items())
    return items

def convert(images_dir: Path, gt_path: Path, mapping_path: Optional[Path], out_path: Path) -> None:
    images_dir = images_dir.resolve()
    image_names = {p.name for p in images_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS}
    if not image_names:
        raise RuntimeError(f"No images found under {images_dir}")

    # קראי קבצים
    gt = json.load(gt_path.open("r", encoding="utf-8"))
    alias: Dict[str,str] = {}
    if mapping_path and mapping_path.exists():
        mapping = json.load(mapping_path.open("r", encoding="utf-8"))
        alias = build_alias_map(mapping, image_names)

    # טען גדלים
    wh = load_image_sizes(images_dir)

    # נבנה COCO
    images: List[Dict[str,Any]] = []
    annotations: List[Dict[str,Any]] = []
    categories = [{"id":1,"name":"apple"}]

    # תמיד מוסיפים *את כל התמונות* (גם אם אין תיבות)
    name_to_id: Dict[str,int] = {}
    img_id = 1
    for name in sorted(image_names):
        w,h = wh.get(name, (None,None))
        images.append({"id": img_id, "file_name": name, "width": w, "height": h})
        name_to_id[name] = img_id
        img_id += 1

    # כעת ננסה לחבר אנוטציות ל-images
    items = extract_items_from_gt(gt)
    ann_id = 1
    unmatched = 0
    for raw_name, rows in items:
        key = norm(raw_name)
        # אם key לא שם קובץ — ננסה למפות
        if key not in name_to_id:
            # דרך alias
            key = alias.get(key, key)
        if key not in name_to_id:
            # לוגיקת ספרות בלבד (לשמות כמו 000001->000001.jpg)
            kd = dig(raw_name)
            if kd:
                cand = next((n for n in name_to_id if n.startswith(kd)), None)
                if cand: key = cand
        if key not in name_to_id:
            unmatched += 1
            continue

        image_id = name_to_id[key]
        for obj in rows:
            bbox = parse_bbox(obj)
            if bbox is None: 
                # ייתכן שה-obj הוא dict עם bbox בפנים (כבר ניסינו), אם אין – דילוג
                continue
            x,y,w,h = bbox
            annotations.append({
                "id": ann_id, "image_id": image_id, "category_id": 1,
                "bbox": [float(x),float(y),float(w),float(h)],
                "area": max(0.0, float(w*h)), "iscrowd": 0
            })
            ann_id += 1

    coco = {
        "info": {"description":"MinneApple detection (normalized)", "version":"1.0"},
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": categories
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(coco), encoding="utf-8")
    print(f"Wrote COCO: {out_path}")
    print(f"images={len(images)}  annotations={len(annotations)}  (unmatched image-refs in GT: {unmatched})")
