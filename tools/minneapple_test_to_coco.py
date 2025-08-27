# tools/minneapple_test_to_coco.py
"""
Utilities for converting "MinneApple" style labels or misc sources into COCO-ish bits.

Public helpers:
- parse_bbox(obj) -> [x, y, w, h] | None
- build_alias_map(A, B)  # overloaded:
    1) categories(list[{id,name}]), aliases(dict alias->name) => alias->category_id
    2) aliases(dict alias->hint), image_names(set/list of actual names) => alias->actual_name
- extract_items_from_gt(iterable[dict]) -> list[tuple[str, dict]]
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple, Union
import os

Number = Union[int, float]

def _to_float_list(x: Iterable[Number]) -> Optional[List[float]]:
    lst = list(x)
    if len(lst) != 4:
        return None
    try:
        return [float(v) for v in lst]
    except Exception:
        return None

def parse_bbox(obj: object) -> Optional[List[float]]:
    """
    Normalize many bbox representations into COCO [x, y, w, h] (floats).
    Accepted inputs:
      - [x, y, w, h] / (x, y, w, h)
      - {"x":..,"y":..,"w":..,"h":..}
      - {"xmin":..,"ymin":..,"xmax":..,"ymax":..}
      - {"left":..,"top":..,"right":..,"bottom":..}
      - {"bbox":[...]} (recurse)
      - "x y w h"  or  "x,y,w,h"
      - None -> None
    Invalid input -> None
    """
    if obj is None:
        return None

    if isinstance(obj, (list, tuple)):
        return _to_float_list(obj)

    if isinstance(obj, dict):
        if "bbox" in obj:
            return parse_bbox(obj.get("bbox"))

        lower = {str(k).lower(): v for k, v in obj.items()}

        # {x,y,w,h}
        if all(k in lower for k in ("x", "y", "w", "h")):
            return _to_float_list([lower["x"], lower["y"], lower["w"], lower["h"]])

        # {xmin,ymin,xmax,ymax}
        if all(k in lower for k in ("xmin", "ymin", "xmax", "ymax")):
            try:
                xmin = float(lower["xmin"]); ymin = float(lower["ymin"])
                xmax = float(lower["xmax"]); ymax = float(lower["ymax"])
            except Exception:
                return None
            w = max(0.0, xmax - xmin)
            h = max(0.0, ymax - ymin)
            return [xmin, ymin, w, h]

        # {left,top,right,bottom}
        if all(k in lower for k in ("left", "top", "right", "bottom")):
            try:
                left = float(lower["left"]); top = float(lower["top"])
                right = float(lower["right"]); bottom = float(lower["bottom"])
            except Exception:
                return None
            w = max(0.0, right - left)
            h = max(0.0, bottom - top)
            return [left, top, w, h]

        return None

    if isinstance(obj, str):
        parts = obj.replace(",", " ").split()
        if len(parts) != 4:
            return None
        try:
            return [float(p) for p in parts]
        except Exception:
            return None

    return None


def build_alias_map(A, B):
    """
    Two modes (auto-detected by types):

    1) Category aliases -> category id:
         A = [{"id": 1, "name": "apple"}, ...]
         B = {"APPLE": "apple", "Pyrus": "pear"}
       returns {"APPLE": 1, "Pyrus": 2, ...}

    2) Image name alias normalization:
         A = {"000123": "000123", "bar": "foo"}
         B = {"000123.jpg", "foo.png"}
       returns {"000123": "000123.jpg", "bar": "foo.png"}
    """
    # Mode 1: categories + aliases
    if isinstance(A, list) and isinstance(B, dict):
        name_to_id = {str(c.get("name", "")).strip().lower(): int(c.get("id"))
                      for c in A if "id" in c and "name" in c}
        out: Dict[str, int] = {}
        for alias, canonical in B.items():
            cname = str(canonical).strip().lower()
            if cname in name_to_id:
                out[alias] = name_to_id[cname]
        return out

    # Mode 2: alias->hint + set/list of actual image names
    if isinstance(A, dict) and isinstance(B, (set, frozenset, list, tuple)):
        image_names = list(B)
        stem_to_full: Dict[str, str] = {}
        for nm in image_names:
            stem, _ = os.path.splitext(nm)
            stem_to_full.setdefault(stem, nm)

        out2: Dict[str, str] = {}
        for alias_key, hint in A.items():
            # exact match by provided hint
            if hint in B:
                out2[alias_key] = hint
                continue
            # match by stem of provided hint
            if hint in stem_to_full:
                out2[alias_key] = stem_to_full[hint]
                continue
            # fallbacks: try alias_key itself
            if alias_key in B:
                out2[alias_key] = alias_key
                continue
            if alias_key in stem_to_full:
                out2[alias_key] = stem_to_full[alias_key]
                continue
            # last resort: keep hint as-is
            out2[alias_key] = hint
        return out2

    return {}


def extract_items_from_gt(gt_iterable: Iterable[dict]):
    """
    Return list of (key, item). Key taken from file_name/filename/image/image_path/id (first that exists).
    """
    out: List[Tuple[str, dict]] = []
    for item in gt_iterable:
        key = (item.get("file_name") or item.get("filename")
               or item.get("image") or item.get("image_path")
               or item.get("id"))
        if key is None:
            continue
        out.append((str(key), item))
    return out
