

from __future__ import annotations
from pathlib import Path
from typing import Dict, Any, Iterable, List
from core.runners.classifier_runner import ClassifierRunner

class ToyDS:
    """Tiny in-memory adapter: 6 samples, 3 classes."""
    def __init__(self, tmp: Path):
        # fake paths (no need to exist for simulate)
        self._samples = []
        y = [0,1,2,0,1,2]
        for i, lab in enumerate(y, start=1):
            self._samples.append({"id": i, "path": str(tmp / f"img_{i}.jpg"), "label": lab})
        self._class_names = ["a","b","c"]

    def iter_samples(self) -> Iterable[Dict[str, Any]]:
        for s in self._samples:
            yield s

    def class_names(self) -> List[str]:
        return self._class_names

    def num_classes(self) -> int:
        return len(self._class_names)

def test_classifier_simulate(tmp_path: Path):
    ds = ToyDS(tmp_path)
    cfg = {
        "simulate": True,
        "batch_size": 2,
        "domain": "P2",
        "benchmark_id": "toy",
        "out_dir": str(tmp_path / "out")
    }
    class Cancel: 
        def is_set(self): return False

    metrics, artifacts = ClassifierRunner().run(ds, cfg, Cancel())
    assert "accuracy" in metrics and "f1" in metrics
    assert (tmp_path / "out" / "predictions.json").exists()
    assert (tmp_path / "out" / "confusion_matrix.png").exists()
