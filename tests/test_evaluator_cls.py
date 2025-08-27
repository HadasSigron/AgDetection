import os
import io
import json
import numpy as np
import pandas as pd
from types import SimpleNamespace
from weed_bench.evaluator_cls import (
    safe_norm_list,
    precision_recall_f1,
    ClassificationEvaluator,
)

import cv2

def test_safe_norm_list_and_precision_basic():
    # Arrange
    arr = ["1", 2.0, 3]
    y_true = [0, 1, 1, 0]
    y_pred = [0, 0, 1, 1]
    # Act
    normed = safe_norm_list(arr)
    per, macro = precision_recall_f1(y_true, y_pred, labels=[0,1])
    # Assert
    assert normed == [1, 2, 3]
    # per-class support
    assert per[0]["support"] == 2
    assert per[1]["support"] == 2
    # macro keys exist
    assert "precision_macro" in macro and "f1_macro" in macro

def make_fake_result_with_probs(probs):
    # simple object with .probs attribute (numpy)
    return SimpleNamespace(probs=np.asarray(probs, dtype=float))

def test_classification_run_batches_and_summarize(tmp_path, monkeypatch):
    # Arrange
    # CSV with two images and labels
    csv = tmp_path / "split.csv"
    df = pd.DataFrame({"image": ["a.jpg", "b.jpg"], "label": ["cat", "dog"]})
    df.to_csv(csv, index=False)

    # create "images" files (paths will be used only for basename)
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    (img_dir / "a.jpg").write_bytes(b"\x00")
    (img_dir / "b.jpg").write_bytes(b"\x00")

    # monkeypatch read_split_csv used in real __init__ (we bypass __init__ here so not needed)
    # build fake evaluator instance without calling __init__
    ev = object.__new__(ClassificationEvaluator)
    ev.csv_path = str(csv)
    ev.images = [str(img_dir / "a.jpg"), str(img_dir / "b.jpg")]
    ev.total = 2
    ev.batch = 2
    # name mapping consistent with CSV
    ev.label_col = "label"
    uniq = ["cat", "dog"]
    ev.name2id = {n:i for i,n in enumerate(uniq)}
    ev.id2name = {v:k for k,v in ev.name2id.items()}
    # set jsonl file
    run_dir = tmp_path / "runs"
    run_dir.mkdir()
    ev.run_dir = str(run_dir)
    ev.jsonl_path = str(run_dir / "results.jsonl")
    ev._jsonl = open(ev.jsonl_path, "a", encoding="utf-8")
    ev._processed = 0
    ev.y_true = []
    ev.y_pred = []
    ev.y_score = []

    # monkeypatch cv2.imread to return a dummy ndarray for both images
    monkeypatch.setattr("cv2.imread", lambda p: np.zeros((10,10,3), dtype=np.uint8))

    # fake model: first image predicted correctly (cat), second predicted wrong (cat instead of dog)
    class FakeModel:
        def predict(self, source, verbose=False, device="cpu"):
            # source is list of numpy images; return one result per image
            return [
                make_fake_result_with_probs([0.9, 0.1]),  # predicts class 0 (cat)
                make_fake_result_with_probs([0.8, 0.2]),  # predicts class 0 (cat) but GT is dog
            ]
    ev.model = FakeModel()

    # Act
    results = list(ev.run_batches(cancel_token={"stop": False}))
    # close jsonl and summarize
    summary = ev.summarize()

    # Assert
    assert "accuracy" in summary
    # correct = 1/2 -> accuracy 0.5
    assert abs(summary["accuracy"] - 0.5) < 1e-6
    ev._jsonl.close()

def test_summarize_no_gt_returns_message(tmp_path):
    # Arrange
    ev = object.__new__(ClassificationEvaluator)
    ev._jsonl = io.StringIO()
    ev.y_true = []
    # Act
    res = ClassificationEvaluator.summarize(ev)
    # Assert
    assert res["accuracy"] == -1.0
    assert "No GT" in res["message"]
