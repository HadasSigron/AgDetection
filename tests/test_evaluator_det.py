from types import SimpleNamespace
import numpy as np
import io
import json
import math
import pytest

from weed_bench.evaluator_det import DetectionEvaluator


def test_detection_num_batches_and_summarize(tmp_path):
    # Arrange
    # Build a DetectionEvaluator instance without running __init__
    ev = object.__new__(DetectionEvaluator)
    ev.total = 25
    ev.batch = 8

    # Sanity: num_batches should ceil(25/8) = 4
    assert ev.num_batches() == 4

    # Arrange summarize: metric returns plain python primitives
    class DummyMetric:
        def compute(self):
            return {"map": 0.123, "per_class": [0.1, 0.2]}

    ev.metric = DummyMetric()

    # emulate open jsonl filehandle required by summarize()
    p = tmp_path / "r.jsonl"
    ev._jsonl = open(p, "a", encoding="utf-8")

    # Act
    res = ev.summarize()

    # Cleanup
    ev._jsonl.close()

    # Assert: types preserved and numeric values match
    assert isinstance(res, dict)
    assert "map" in res and math.isclose(res["map"], 0.123, rel_tol=1e-9)
    assert "per_class" in res and isinstance(res["per_class"], list)
    assert all(math.isclose(a, b, rel_tol=1e-9) for a, b in zip(res["per_class"], [0.1, 0.2]))


def test_detection_summarize_converts_numpy_and_torch_like(tmp_path):
    # Arrange: DetectionEvaluator minimal instance
    ev = object.__new__(DetectionEvaluator)
    # metric returns numpy types
    def metric_np():
        return {"map": np.float64(0.456), "per_class": np.array([0.4, 0.6])}

    ev.metric = SimpleNamespace(compute=metric_np)
    ev._jsonl = open(tmp_path / "r.jsonl", "a", encoding="utf-8")

    # Act
    res_np = ev.summarize()
    ev._jsonl.close()

    # Assert numpy -> python types
    assert isinstance(res_np["map"], float)
    assert math.isclose(res_np["map"], float(np.float64(0.456)), rel_tol=1e-9)
    assert isinstance(res_np["per_class"], list)
    assert all(isinstance(x, float) for x in res_np["per_class"])

    # Arrange: metric returns torch-like objects (detach().cpu().numpy())
    class TorchLike:
        def __init__(self, data):
            self._data = np.asarray(data)
        def detach(self):
            return self
        def cpu(self):
            return self
        def numpy(self):
            return self._data

    def metric_torchlike():
        return {"map": TorchLike(np.array(0.789)), "per_class": TorchLike(np.array([0.7, 0.8]))}

    ev.metric = SimpleNamespace(compute=metric_torchlike)
    ev._jsonl = open(tmp_path / "r2.jsonl", "a", encoding="utf-8")

    # Act
    res_torch = ev.summarize()
    ev._jsonl.close()

    # Assert torch-like -> python primitives
    assert isinstance(res_torch["map"], float)
    assert math.isclose(res_torch["map"], 0.789, rel_tol=1e-9)
    assert isinstance(res_torch["per_class"], list)
    assert all(isinstance(x, float) for x in res_torch["per_class"])
    assert res_torch["per_class"] == pytest.approx([0.7, 0.8], rel=1e-9)


def test_summarize_handles_nested_and_misc_types(tmp_path):
    # Arrange: ensure summarize's to_py handles dicts/lists and fallback conversion
    ev = object.__new__(DetectionEvaluator)

    class DummyMetric:
        def compute(self):
            # mix of types: int, numpy scalars, lists, dicts
            return {
                "simple": 1,
                "np_scalar": np.float32(0.321),
                "arr": np.array([1, 2, 3]),
                "nested": {"a": np.float64(0.111), "b": [np.float64(0.222), 3]},
            }

    ev.metric = DummyMetric()
    ev._jsonl = open(tmp_path / "r.jsonl", "a", encoding="utf-8")

    # Act
    out = ev.summarize()
    ev._jsonl.close()

    # Assert converted types are plain Python numbers/containers
    assert isinstance(out["simple"], (int, float))
    assert isinstance(out["np_scalar"], float)
    assert isinstance(out["arr"], list)
    assert isinstance(out["nested"], dict)
    assert isinstance(out["nested"]["a"], float)
    assert isinstance(out["nested"]["b"], list)


@pytest.mark.parametrize("total,batch,expected", [
    (1, 1, 1),
    (8, 8, 1),
    (9, 8, 2),
    (24, 8, 3),
    (25, 8, 4),
])
def test_num_batches_various(total, batch, expected):
    # Arrange
    ev = object.__new__(DetectionEvaluator)
    ev.total = total
    ev.batch = batch

    # Act / Assert
    assert ev.num_batches() == expected
