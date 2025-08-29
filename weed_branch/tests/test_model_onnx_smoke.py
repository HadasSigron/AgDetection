import types
import numpy as np
import model_onnx

class FakeSession:
    """Fake onnxruntime.InferenceSession that mimics YOLOv8-seg ONNX outputs."""
    def __init__(self, path, sess_options=None, providers=None):
        self._inputs = [types.SimpleNamespace(name="images")]

    def get_inputs(self):
        return self._inputs

    def run(self, *_args, **_kwargs):
        # Return (det, proto) with correct shapes
        N = 3
        det = np.zeros((1, 116, N), dtype=np.float32)
        for i in range(N):
            det[0, 0, i] = 256
            det[0, 1, i] = 256
            det[0, 2, i] = 160
            det[0, 3, i] = 160
            det[0, 4 + 0, i] = 0.9
            det[0, 84:, i] = 0.5
        proto = np.ones((1, 32, 128, 128), dtype=np.float32) * 0.1
        return det, proto

def test_infer_mask_union_smoke(monkeypatch):
    import onnxruntime as ort
    monkeypatch.setattr(ort, "InferenceSession", FakeSession, raising=True)

    model = model_onnx.ONNXSegModel("fake.onnx", providers=["CPUExecutionProvider"])
    img = (np.random.rand(300, 400, 3) * 255).astype(np.uint8)

    mask = model.infer_mask_union(img_rgb=img, input_size=(512, 512), conf_th=0.25, top_k=5)
    assert mask.dtype == np.bool_
    assert mask.shape == img.shape[:2]
    assert mask.any() and not mask.all()

def test_infer_mask_union_high_conf_empty(monkeypatch):
    import onnxruntime as ort
    monkeypatch.setattr(ort, "InferenceSession", FakeSession, raising=True)

    model = model_onnx.ONNXSegModel("fake.onnx", providers=["CPUExecutionProvider"])
    img = np.zeros((128, 128, 3), dtype=np.uint8)

    mask = model.infer_mask_union(img_rgb=img, input_size=(512, 512), conf_th=0.999, top_k=5)
    assert not mask.any()
