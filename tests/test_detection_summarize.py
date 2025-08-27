from types import SimpleNamespace
import numpy as np
from weed_bench.evaluator_det import DetectionEvaluator

def test_detection_summarize_converts_numpy(tmp_path):
    ev = DetectionEvaluator.__new__(DetectionEvaluator)
    ev.metric = SimpleNamespace(compute=lambda: {"map": np.float64(0.123), "per_class": np.array([0.1,0.2])})
    ev._jsonl = open(tmp_path / "r.jsonl", "a", encoding="utf-8")
    res = ev.summarize()
    assert isinstance(res["map"], float)
    assert isinstance(res["per_class"][0], float)
    ev._jsonl.close()
