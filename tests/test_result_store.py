import json, os, time
from pathlib import Path
from ag_detection_p3.result_store import ResultStore

def test_result_store_save_load_and_signatures(tmp_path):
    ds = tmp_path / "dataset"
    ds.mkdir()
    ann = ds / "annotations.json"
    ann.write_text(json.dumps({"images":[{"id":1,"file_name":"x.jpg"}],
                               "annotations":[], "categories":[{"id":1,"name":"apple"}]}), encoding="utf-8")
    model = tmp_path / "m.pt"
    model.write_bytes(b"x")

    store = ResultStore(str(ds))
    store.open()
    store.set_meta(str(model), str(ann))
    store.save_prediction(1, [{"image_id":1,"category_id":1,"bbox":[1,2,3,4],"score":0.9}])
    store.close()

    store2 = ResultStore(str(ds))
    store2.open()
    assert store2.is_compatible(str(model), str(ann)) is True
    assert store2.has_image(1)
    preds = store2.load_all_predictions()
    assert preds and preds[0]["bbox"] == [1,2,3,4]

    # touch model => mtime changes => not compatible
    time.sleep(0.01)
    model.write_bytes(b"y")
    assert store2.is_compatible(str(model), str(ann)) is False
