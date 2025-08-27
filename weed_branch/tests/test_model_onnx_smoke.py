import types
import numpy as np
import cv2
import builtins

import model_onnx


class FakeSession:
    """Fake onnxruntime.InferenceSession that mimics YOLOv8-seg ONNX outputs."""
    def __init__(self, path, sess_options=None, providers=None):
        # Pretend we have a single input named 'images'
        In = types.SimpleNamespace(name="images")
        self._inputs = [In]

    def get_inputs(self):
        return self._inputs

    def run(self, *_args, **_kwargs):
        # Return (det, proto) with the right shapes:
        # det: (1, 116, N), proto: (1, 32, 128, 128)
        N = 3
        det = np.zeros((1, 116, N), dtype=np.float32)

        # Boxes (cx, cy, w, h) roughly centered for input 512x512
        for i in range(N):
            det[0, 0, i] = 256  # cx
            det[0, 1, i] = 256  # cy
            det[0, 2, i] = 160  # w
            det[0, 3, i] = 160  # h

            # Class scores 4:84 — set one class high so obj_conf >= conf_th
            det[0, 4 + 0, i] = 0.9

            # Coeffs 84:116 — something non-zero
            det[0, 84:, i] = 0.5

        # Proto features (1, 32, 128, 128)
        proto = np.ones((1, 32, 128, 128), dtype=np.float32) * 0.1
        return det, proto


def test_infer_mask_union_smoke(monkeypatch):
    # Patch onnxruntime.InferenceSession used inside ONNXSegModel
    import onnxruntime as ort
    monkeypatch.setattr(ort, "InferenceSession", FakeSession, raising=True)

    model = model_onnx.ONNXSegModel("fake.onnx", providers=["CPUExecutionProvider"])

    # Create a small synthetic RGB image (random)
    img = (np.random.rand(300, 400, 3) * 255).astype(np.uint8)

    mask = model.infer_mask_union(
        img_rgb=img,
        input_size=(512, 512),
        conf_th=0.25,
        top_k=5
    )

    # Assertions: boolean mask with the same HxW as input
    assert mask.dtype == np.bool_, "Expected boolean mask"
    assert mask.shape == img.shape[:2], "Mask must match input image spatial size"

    # Shouldn’t be all False (since we crafted high conf)
    assert mask.any(), "Expected some True values in predicted mask"

    # And not necessarily all True (after cropping to boxes)
    assert not mask.all(), "Expected partial coverage, not a full True mask"
