from __future__ import annotations
from pathlib import Path
import json
import pandas as pd
from core.reporting.reporter import Reporter

def test_reporter_saves_metrics_and_predictions(tmp_path: Path):
    # Arrange
    rep = Reporter(tmp_path)
    payload = {
        "run_id": "abc",
        "metrics": {"accuracy": 0.9, "f1_macro": 0.8},
        "class_names": ["class_a", "class_b"],
        "targets": [0, 1, 0, 1],
        "preds": [0, 1, 1, 1],
        "rows": [
            {"path": "/p/0.png", "pred_index": 0, "pred_label": "class_a", "prob": 0.7},
            {"path": "/p/1.png", "pred_index": 1, "pred_label": "class_b", "prob": 0.9},
        ],
    }
    # Act
    rep.save_metrics("abc", payload)
    rep.save_predictions("abc", payload["rows"])
    rep.save_confmat("abc", payload["targets"], payload["preds"], payload["class_names"])
    # Assert
    assert (tmp_path / "abc_metrics.json").exists()
    assert (tmp_path / "abc_preds.csv").exists()
    assert (tmp_path / "abc_confusion.png").exists()
    with open(tmp_path / "abc_metrics.json", "r", encoding="utf-8") as fh:
        data = json.load(fh)
    assert "metrics" in data and "accuracy" in data["metrics"]
    df = pd.read_csv(tmp_path / "abc_preds.csv")
    assert {"path", "pred_index", "pred_label", "prob"} <= set(df.columns)
