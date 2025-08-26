"""
result_store.py
~~~~~~~~~~~~~~~

A tiny, dependency-free store that persists per-image predictions to disk so
runs can be *resumed* later. Data is stored as JSON under the dataset folder.

File layout:
  <dataset_path>/
    .ag_results.json   # {"preds": {"<image_id>": [detections...] }, "meta": {...}}

Each detection is a COCO-style dict: {
  "image_id": int,
  "category_id": int,
  "bbox": [x, y, w, h],
  "score": float
}

'meta' stores signatures of the model and annotations so we can auto-reset
when either changes (path+mtime for the model, SHA1 for annotations).
"""

from __future__ import annotations
import json
import os
import hashlib
from typing import Dict, List, Any, Set


def _sha1(path: str) -> str | None:
    """Compute SHA1 for a file; return None if file is missing."""
    if not os.path.exists(path):
        return None
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class ResultStore:
    def __init__(self, dataset_path: str) -> None:
        self.dataset_path = dataset_path
        self.file_path = os.path.join(dataset_path, ".ag_results.json")
        self._data: Dict[str, Any] = {"preds": {}, "meta": {}}
        self._opened = False

    # ---------- lifecycle ----------
    def open(self) -> None:
        """Load file if exists; otherwise start empty."""
        os.makedirs(self.dataset_path, exist_ok=True)
        if os.path.isfile(self.file_path):
            try:
                with open(self.file_path, "r", encoding="utf-8") as f:
                    self._data = json.load(f)
            except Exception:
                # Corrupted file → start fresh
                self._data = {"preds": {}, "meta": {}}
        # Ensure required keys exist
        if "preds" not in self._data or not isinstance(self._data["preds"], dict):
            self._data["preds"] = {}
        if "meta" not in self._data or not isinstance(self._data["meta"], dict):
            self._data["meta"] = {}
        self._opened = True

    def close(self) -> None:
        """Persist data back to disk."""
        if not self._opened:
            return
        tmp = self.file_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self._data, f)
        os.replace(tmp, self.file_path)
        self._opened = False

    # ---------- meta/signature ----------
    def set_meta(self, model_path: str, ann_path: str) -> None:
        """Record current model+annotations signatures."""
        self._data["meta"] = {
            "model_path": os.path.abspath(model_path) if model_path else None,
            "model_mtime": os.path.getmtime(model_path) if model_path and os.path.exists(model_path) else None,
            "ann_path": os.path.abspath(ann_path) if ann_path else None,
            "ann_sha1": _sha1(ann_path) if ann_path else None,
        }

    def is_compatible(self, model_path: str, ann_path: str) -> bool:
        """Return True if saved results match the same model + annotations."""
        m = self._data.get("meta", {})
        if not m:
            return False
        same_model = (
            m.get("model_path") == (os.path.abspath(model_path) if model_path else None)
            and m.get("model_mtime") == (os.path.getmtime(model_path) if model_path and os.path.exists(model_path) else None)
        )
        same_ann = (
            m.get("ann_path") == (os.path.abspath(ann_path) if ann_path else None)
            and m.get("ann_sha1") == (_sha1(ann_path) if ann_path else None)
        )
        return bool(same_model and same_ann)

    # ---------- querying ----------
    def get_completed_image_ids(self) -> Set[int]:
        """Return image_ids that already have predictions saved."""
        preds = self._data.get("preds", {})
        return {int(k) for k in preds.keys()}

    def has_image(self, image_id: int) -> bool:
        return str(image_id) in self._data.get("preds", {})

    def load_all_predictions(self) -> List[Dict[str, Any]]:
        """Flatten all saved detections across images into one list."""
        out: List[Dict[str, Any]] = []
        preds = self._data.get("preds", {})
        for _, det_list in preds.items():
            if isinstance(det_list, list):
                out.extend(det_list)
        return out

    # ---------- updates ----------
    def clear(self) -> None:
        """Remove all saved predictions (keeps meta intact until next set_meta)."""
        self._data["preds"] = {}

    def save_prediction(self, image_id: int, det_list: List[Dict[str, Any]]) -> None:
        """
        Upsert predictions for a single image.
        det_list must be a list of COCO-style detection dicts (see module docstring).
        """
        if "preds" not in self._data or not isinstance(self._data["preds"], dict):
            self._data["preds"] = {}
        self._data["preds"][str(image_id)] = det_list
