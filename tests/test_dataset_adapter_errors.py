import json, pytest
def test_coco_adapter_missing_keys_raises(tmp_path, monkeypatch):
    class FakeCOCO:
        def __init__(self, p): self.dataset={"images":[],"annotations":[],"categories":[]}
        def getAnnIds(self, imgIds=None): return []
        def loadAnns(self, ids): return []
        def loadRes(self, p): return FakeCOCO(p)
    from ag_detection_p3 import dataset_adapter as D
    # COCO exists
    monkeypatch.setattr(D, "COCO", FakeCOCO)
    images = tmp_path / "images"; images.mkdir()
    ann_path = tmp_path / "annotations.json"
    # Image without name/path → KeyError
    ann_path.write_text(json.dumps({"images":[{"id":1}], "annotations":[], "categories":[]}), encoding="utf-8")
    with pytest.raises(KeyError):
        D.COCOAdapter(str(images), str(ann_path))
