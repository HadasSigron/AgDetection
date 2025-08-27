import json, os
def test_runner_yolo_pt_flow(tmp_path, monkeypatch):
    # Fakes
    class FakeCOCO:
        def __init__(self, p):
            # p can be a path to a COCO dict (GT) or a path to a list of predictions, or literally [] / a list of predictions
            if isinstance(p, list):
                data = p
            else:
                with open(p, "r", encoding="utf-8") as f:
                    data = json.load(f)
            # If data is a list (predictions), wrap it in a minimal COCO structure for FakeEval
            if isinstance(data, list):
                self.dataset = {"images": [], "annotations": [], "categories": []}
            else:
                self.dataset = data
            self.imgs = {img["id"]: img for img in self.dataset.get("images", [])}

        def loadRes(self, p):
            return FakeCOCO(p)

        def getAnnIds(self, imgIds=None):
            anns = self.dataset.get("annotations", [])
            if imgIds is None:
                return [a["id"] for a in anns]
            return [a["id"] for a in anns if a.get("image_id") in imgIds]

        def loadAnns(self, ids):
            idset = set(ids)
            return [a for a in self.dataset.get("annotations", []) if a.get("id") in idset]


    class FakeEval:
        def __init__(self, gt, dt, iouType="bbox"): pass
        def evaluate(self): pass
        def accumulate(self): pass
        def summarize(self): pass
        @property
        def stats(self): return [0]*12

    class Arr:
        def __init__(self, data): self._d = data
        def cpu(self): return self
        def numpy(self): return self._d

    class Boxes:
        def __init__(self):
            self.xyxy = Arr([[1.0,2.0,6.0,7.0]])
            self.conf = Arr([0.9])
            self.cls  = Arr([0])

        def __len__(self): return 1

    class Result:
        def __init__(self): self.boxes = Boxes()

    class FakeYOLO:
        def __init__(self, path): self.names = {0: "apple"}
        def __call__(self, image_path, verbose=False): return [Result()]

    from ag_detection_p3 import runner as R
    monkeypatch.setattr(R, "COCO", FakeCOCO)
    monkeypatch.setattr(R, "COCOeval", FakeEval)
    monkeypatch.setattr(R, "YOLO", FakeYOLO)

    ds = tmp_path / "ds"
    (ds / "images").mkdir(parents=True)
    (ds / "images" / "im.jpg").write_bytes(b"\x00")
    (ds / "annotations.json").write_text(
        json.dumps({"images":[{"id":1,"file_name":"im.jpg"}],
                    "annotations":[],
                    "categories":[{"id":1,"name":"apple"}]}), encoding="utf-8"
    )

    model_path = tmp_path / "m.pt"
    model_path.write_bytes(b"x")
    run = R.FruitDetectionRunner(model_path=str(model_path), dataset_path=str(ds), resume=False)
    metrics = run._run_impl()
    assert metrics["mode"] == "YOLO(.pt)"
    assert metrics["ImagesDone"] == 1
