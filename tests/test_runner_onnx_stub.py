# tests/test_runner_onnx_stub.py
import json

def test_runner_onnx_stub_flow(tmp_path, monkeypatch):
    class FakeCOCO:
        def __init__(self, p):
            # p יכול להיות path ל-JSON (GT או חיזויים) או list של חיזויים
            if isinstance(p, list):
                data = p
            else:
                with open(p, "r", encoding="utf-8") as f:
                    data = json.load(f)
            # אם data הוא list של חיזויים → עטיפה למבנה COCO מינימלי
            self.dataset = {"images": [], "annotations": [], "categories": []} if isinstance(data, list) else data
            self.imgs = {img["id"]: img for img in self.dataset.get("images", [])}

        def loadRes(self, p):
            return FakeCOCO(p)

        def getAnnIds(self, imgIds=None): return []
        def loadAnns(self, ids): return []

    class FakeEval:
        def __init__(self, gt, dt, iouType="bbox"): pass
        def evaluate(self): pass
        def accumulate(self): pass
        def summarize(self): pass
        @property
        def stats(self): return [0]*12

    class FakeORT:
        class InferenceSession:
            def __init__(self, *a, **k): pass

    from ag_detection_p3 import runner as R
    monkeypatch.setattr(R, "COCO", FakeCOCO)
    monkeypatch.setattr(R, "COCOeval", FakeEval)
    monkeypatch.setattr(R, "ALLOW_ONNX_STUB", True)
    monkeypatch.setattr(R, "ort", FakeORT)

    ds = tmp_path / "ds"
    (ds / "images").mkdir(parents=True)
    (ds / "images" / "im.jpg").write_bytes(b"\x00")
    (ds / "annotations.json").write_text(
        json.dumps({"images":[{"id":1,"file_name":"im.jpg"}],
                    "annotations":[],
                    "categories":[{"id":1,"name":"apple"}]}),
        encoding="utf-8"
    )

    model_path = tmp_path / "m.onnx"
    model_path.write_bytes(b"x")
    metrics = R.FruitDetectionRunner(str(model_path), str(ds), resume=False)._run_impl()
    assert metrics["mode"] == "ONNX"
    assert metrics["ImagesDone"] == 1
