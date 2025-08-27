import json

def test_runner_yolo_class_mapping_fail(tmp_path, monkeypatch):
    class FakeCOCO:
        def __init__(self, p):
            with open(p, "r", encoding="utf-8") as f:
                self.dataset = json.load(f)
            self.imgs = {img["id"]: img for img in self.dataset.get("images", [])}
        def getAnnIds(self, imgIds=None): return []
        def loadAnns(self, ids): return []
        def loadRes(self, p): return FakeCOCO(p)

    class FakeEval:
        def __init__(self, gt, dt, iouType="bbox"): pass
        def evaluate(self): pass
        def accumulate(self): pass
        def summarize(self): pass
        @property
        def stats(self): return [0]*12

    class FakeYOLO:
        def __init__(self, path): self.names = {0: "banana"}  # not matching names in GT

    from ag_detection_p3 import runner as R
    monkeypatch.setattr(R, "COCO", FakeCOCO)
    monkeypatch.setattr(R, "COCOeval", FakeEval)
    monkeypatch.setattr(R, "YOLO", FakeYOLO)

    ds = tmp_path / "ds"
    (ds / "images").mkdir(parents=True)
    (ds / "images" / "im.jpg").write_bytes(b"\x00")
    (ds / "annotations.json").write_text(
        json.dumps({
            "images":[{"id":1,"file_name":"im.jpg"}],
            "annotations":[],
            "categories":[{"id":1,"name":"apple"}, {"id":2,"name":"pear"}]  # >1 categories
        }),
        encoding="utf-8"
    )
    model_path = tmp_path / "m.pt"; model_path.write_bytes(b"x")
    metrics = R.FruitDetectionRunner(str(model_path), str(ds), resume=False)._run_impl()
    assert "error" in metrics and "Could not map YOLO classes" in metrics["error"]
