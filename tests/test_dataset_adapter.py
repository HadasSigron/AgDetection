import json, os
from pathlib import Path

def test_coco_adapter_normalizes_file_name(tmp_path, monkeypatch):
    # Fake COCO that reads json path and exposes imgs dict + ann getters
    class FakeCOCO:
        def __init__(self, p):
            if isinstance(p, list):  # loadRes([]) case
                self.dataset = {"images": [], "annotations": [], "categories": []}
            else:
                with open(p, "r", encoding="utf-8") as f:
                    self.dataset = json.load(f)
            self.imgs = {img["id"]: img for img in self.dataset.get("images", [])}
        def getAnnIds(self, imgIds=None):
            return []
        def loadAnns(self, ids):
            return []
        def loadRes(self, p):
            return FakeCOCO(p)

    from ag_detection_p3 import dataset_adapter
    monkeypatch.setattr(dataset_adapter, "COCO", FakeCOCO)

    images = tmp_path / "images"
    images.mkdir()
    (images / "a.jpg").write_bytes(b"\x00")
    (images / "b.jpg").write_bytes(b"\x00")

    ann = {
        "images": [
            {"id": 1, "filename": "a.jpg"},
            {"id": 2, "path": str(images / "b.jpg")},
        ],
        "annotations": [],
        "categories": [{"id":1, "name":"apple"}],
    }
    ann_path = tmp_path / "annotations.json"
    ann_path.write_text(json.dumps(ann), encoding="utf-8")

    adapter = dataset_adapter.COCOAdapter(str(images), str(ann_path))
    # if we get here without exceptions, normalization worked
    assert len(adapter) == 2
    # iter_items yields full file paths that exist
    paths = [p for (p, _anns) in adapter.iter_items()]
    for p in paths:
        assert Path(p).exists()
