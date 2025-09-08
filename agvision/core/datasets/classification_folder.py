"""Classification adapter (ImageFolder-like) (placeholder)."""




from __future__ import annotations
from pathlib import Path
from typing import Dict, Any, Iterable, List
import itertools

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

class ClassificationFolder:
    """
    Simple ImageFolder-like adapter:
    root/
      class_a/*.jpg
      class_b/*.jpg
    """
    def __init__(self, root_dir: str):
        self.root = Path(root_dir)
        if not self.root.exists():
            raise FileNotFoundError(f"classification root not found: {root_dir}")

        # class names from subfolders (sorted for determinism)
        classes = [d.name for d in self.root.iterdir() if d.is_dir()]
        classes.sort()
        self._class_names = classes
        self._cls2idx = {c: i for i, c in enumerate(self._class_names)}

        samples: List[Dict[str, Any]] = []
        running_id = 1
        for cname in self._class_names:
            cdir = self.root / cname
            files = [p for p in cdir.rglob("*") if p.suffix.lower() in IMG_EXTS]
            files.sort()
            for p in files:
                samples.append({
                    "id": running_id,
                    "path": str(p),
                    "label": int(self._cls2idx[cname]),
                })
                running_id += 1

        self._samples = samples

    # ---- API expected by ClassifierRunner ----
    def iter_samples(self) -> Iterable[Dict[str, Any]]:
        for s in self._samples:
            yield s

    def class_names(self) -> List[str]:
        return self._class_names

    def num_classes(self) -> int:
        return len(self._class_names)

    def image_count(self) -> int:
        return len(self._samples)
