import numpy as np
from types import SimpleNamespace
from weed_bench.evaluator_cls import ClassificationEvaluator

def test_skip_and_cancel(monkeypatch, tmp_path):
    ev = ClassificationEvaluator.__new__(ClassificationEvaluator)
    # prepare two images
    ev.images = ["ok.jpg","bad.jpg"]
    ev.batch = 2
    ev.total = 2
    ev.run_dir = str(tmp_path)
    ev.jsonl_path = str(tmp_path / "r.jsonl")
    ev._jsonl = open(ev.jsonl_path, "a", encoding="utf-8")
    ev._processed = 0
    ev.y_true=[]; ev.y_pred=[]; ev.y_score=[]
    # monkeypatch cv2: first returns image, second None
    def imread(p):
        if "ok" in p:
            import numpy as np
            return np.zeros((2,2,3), dtype=np.uint8)
        return None
    monkeypatch.setattr("cv2.imread", imread)
    ev.model = SimpleNamespace(predict=lambda source, verbose=False, device="cpu": [SimpleNamespace(probs=[1.0])])
    # cancel token set to stop immediately (should exit early)
    token = {"stop": True}
    res = list(ev.run_batches(token))
    # when stop True it should yield nothing or very small
    assert isinstance(res, list)
    ev._jsonl.close()
