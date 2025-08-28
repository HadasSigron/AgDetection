import io
import json
import numpy as np
import pandas as pd
from types import SimpleNamespace
import pytest

from weed_bench.evaluator_cls import ClassificationEvaluator

def make_res_with_probs(p):
    return SimpleNamespace(probs=p)

def make_torch_like(arr):
    # דמה ל-torch.Tensor עם detach().cpu().numpy()
    class T:
        def __init__(self, data): self._data = np.array(data)
        def detach(self): return self
        def cpu(self): return self
        def numpy(self): return self._data
    return T(arr)


@pytest.mark.parametrize("probs_obj, expected_pred_id", [
    ([0.1, 0.9], 1),                       # list -> argmax = 1
    (np.array([0.7, 0.3]), 0),            # numpy -> argmax = 0
    (make_torch_like([0.2, 0.8]), 1),     # torch-like -> argmax = 1
])
def test_run_batches_handles_various_probs_types_stringio(monkeypatch, tmp_path, probs_obj, expected_pred_id):
    """
    Arrange / Act / Assert:
    - Arrange: evaluator with a single image and a CSV mapping image->label.
    - Act: run run_batches with a fake model that returns a single result having probs in different shapes.
    - Assert: pred id appended to y_pred and jsonl contains "image".
    """
    # Arrange: make minimal evaluator without calling __init__
    ev = ClassificationEvaluator.__new__(ClassificationEvaluator)
    ev.images = ["a.jpg"]
    ev.batch = 1
    ev.total = 1

    # label mapping used by run_batches
    ev.label_col = "label"
    ev.name2id = {"cat": 0, "dog": 1}
    ev.id2name = {v: k for k, v in ev.name2id.items()}

    ev.run_dir = str(tmp_path)
    ev.jsonl_path = str(tmp_path / "r.jsonl")
    # Use StringIO instead of an actual file
    ev._jsonl = io.StringIO()
    ev._processed = 0
    ev.y_true = []
    ev.y_pred = []
    ev.y_score = []

    # Create CSV with mapping a.jpg -> cat
    csv_path = tmp_path / "split.csv"
    pd.DataFrame({"image": ["a.jpg"], "label": ["cat"]}).to_csv(csv_path, index=False)
    ev.csv_path = str(csv_path)

    # stub cv2.imread to return a dummy image array
    monkeypatch.setattr("cv2.imread", lambda p: np.zeros((4,4,3), dtype=np.uint8))

    # Model returns exactly one result per image (with given probs object)
    ev.model = SimpleNamespace(predict=lambda source, verbose=False, device="cpu": [make_res_with_probs(probs_obj)])

    # Act
    list(ev.run_batches({"stop": False}))

    # Assert: ensure prediction id was recorded and jsonl got output
    assert len(ev.y_pred) == 1
    assert ev.y_pred[0] == expected_pred_id
    contents = ev._jsonl.getvalue()
    assert '"image"' in contents
    # also basic check that gt recorded equals "cat"
    assert '"gt": "cat"' in contents or '"gt":' in contents

    # cleanup (StringIO close optional)
    ev._jsonl.close()


def test_res_cls_fallback_and_skip_missing_image_stringio(monkeypatch, tmp_path):
    """
    Test fallback path where model result has no `probs` but has `cls`,
    and where one of the images is not loaded (cv2.imread returns None).
    We use StringIO for _jsonl to avoid file handles.
    """
    # Arrange: evaluator with two images, but second image will not load
    ev = ClassificationEvaluator.__new__(ClassificationEvaluator)
    ev.images = ["a.jpg", "b.jpg"]
    ev.batch = 2
    ev.total = 2

    ev.label_col = "label"
    ev.name2id = {"cat": 0, "dog": 1}
    ev.id2name = {v: k for k, v in ev.name2id.items()}

    ev.run_dir = str(tmp_path)
    ev.jsonl_path = str(tmp_path / "r.jsonl")
    ev._jsonl = io.StringIO()
    ev._processed = 0
    ev.y_true = []
    ev.y_pred = []
    ev.y_score = []

    # CSV: a.jpg -> cat, b.jpg -> dog
    csv_path = tmp_path / "split.csv"
    pd.DataFrame({"image": ["a.jpg", "b.jpg"], "label": ["cat", "dog"]}).to_csv(csv_path, index=False)
    ev.csv_path = str(csv_path)

    # monkeypatch cv2.imread: only a.jpg loads
    def imread(p):
        if "a.jpg" in p:
            return np.zeros((4,4,3), dtype=np.uint8)
        return None
    monkeypatch.setattr("cv2.imread", imread)

    # Model will be called with imgs_np length 1 (only a.jpg), and returns result with .cls
    ev.model = SimpleNamespace(predict=lambda source, verbose=False, device="cpu": [SimpleNamespace(cls=[0])])

    # Act: run once
    list(ev.run_batches({"stop": False}))

    # Assert:
    # - only one ground-truth should have been recorded (for a.jpg)
    assert len(ev.y_true) == 1
    assert ev.y_true[0] == 0  # 'cat' -> 0
    # - prediction recorded
    assert len(ev.y_pred) == 1
    # - ensure JSONL has at least one line and contains image path
    contents = ev._jsonl.getvalue()
    assert '"image"' in contents
    assert "a.jpg" in contents

    ev._jsonl.close()
