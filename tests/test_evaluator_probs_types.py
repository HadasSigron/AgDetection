import numpy as np
from types import SimpleNamespace
import pandas as pd

from weed_bench.evaluator_cls import ClassificationEvaluator

def make_result(probs):
    return SimpleNamespace(probs=probs)

def test_run_batches_handles_list_and_numpy(monkeypatch, tmp_path):
    # Arrange: minimal evaluator without __init__
    ev = ClassificationEvaluator.__new__(ClassificationEvaluator)
    ev.images = ["a.jpg"]
    ev.batch = 1
    ev.total = 1
    ev.label_col = "label"
    ev.name2id = {"cat": 0}
    ev.id2name = {0: "cat"}
    ev.run_dir = str(tmp_path)
    ev.jsonl_path = str(tmp_path / "res.jsonl")
    ev._jsonl = open(ev.jsonl_path, "a", encoding="utf-8")
    ev._processed = 0
    ev.y_true = []
    ev.y_pred = []
    ev.y_score = []

    # create CSV that maps image -> label (the code reads this file)
    csv_path = tmp_path / "split.csv"
    pd.DataFrame({"image": ["a.jpg"], "label": ["cat"]}).to_csv(csv_path, index=False)
    ev.csv_path = str(csv_path)

    # stub cv2.imread to return a dummy image
    monkeypatch.setattr("cv2.imread", lambda p: np.zeros((2,2,3), dtype=np.uint8))

    # 1) test list of probs
    ev.model = SimpleNamespace(predict=lambda source, verbose=False, device="cpu":
                               [make_result([0.1, 0.9])])
    # Act: should not raise
    list(ev.run_batches({"stop": False}))

    # reset some state so next run is clean
    ev.y_pred.clear()
    ev.y_score.clear()
    # 2) test numpy array probs
    ev.model = SimpleNamespace(predict=lambda source, verbose=False, device="cpu":
                               [make_result(np.array([0.8, 0.2]))])
    list(ev.run_batches({"stop": False}))

    ev._jsonl.close()
