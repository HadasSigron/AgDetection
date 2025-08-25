# core/reporting/reporter.py
from __future__ import annotations
from pathlib import Path
import json, csv
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

class Reporter:
    def __init__(self, out_dir: Path):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def save_metrics(self, run_id: str, metrics: dict):
        (self.out_dir / f"{run_id}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    def save_predictions(self, run_id: str, rows: list[dict]):
        if not rows: return
        path = self.out_dir / f"{run_id}_preds.csv"
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)

    def save_confmat(self, run_id: str, y_true: list[int], y_pred: list[int], labels: list[str]):
        if not y_true or not y_pred: return
        cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
        fig = plt.figure()
        plt.imshow(cm, interpolation="nearest")
        plt.title("Confusion Matrix")
        plt.xticks(np.arange(len(labels)), labels, rotation=45, ha="right")
        plt.yticks(np.arange(len(labels)), labels)
        plt.colorbar()
        plt.tight_layout()
        fig.savefig(self.out_dir / f"{run_id}_confusion.png", dpi=160)
        plt.close(fig)
