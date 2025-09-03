from weed_bench.evaluator_det import DetectionEvaluator
import os

def test_detection_num_batches_and_summarize(tmp_path):
    # Arrange: create a fake DetectionEvaluator object without init
    ev = object.__new__(DetectionEvaluator)
    ev.total = 25
    ev.batch = 8
    # num_batches should use ceil
    assert ev.num_batches() == 4

    # test summarize with a dummy metric (returns python primitives)
    class DummyMetric:
        def compute(self):
            return {"map": 0.123, "per_class": [0.1, 0.2]}
    ev.metric = DummyMetric()
    # create dummy jsonl and set filehandle
    p = tmp_path / "r.jsonl"
    ev._jsonl = open(p, "a", encoding="utf-8")
    res = ev.summarize()
    assert "map" in res
    ev._jsonl.close()
