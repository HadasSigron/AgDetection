import json, os
from ag_detection_p3.result_store import ResultStore, _sha1

def test_result_store_corrupted_file_and_clear_keeps_meta(tmp_path):
    ds = tmp_path / "dataset"; ds.mkdir()
    bad = ds / ".ag_results.json"; bad.write_text("{not-json", encoding="utf-8")

    rs = ResultStore(str(ds))
    rs.open()  # won't crash on a corrupted file
    # set meta and save an image
    ann = ds / "annotations.json"; ann.write_text('{"images":[],"annotations":[],"categories":[]}', encoding="utf-8")
    model = tmp_path / "m.pt"; model.write_bytes(b"x")
    rs.set_meta(str(model), str(ann))
    meta_before = dict(rs._data["meta"])
    rs.save_prediction(42, [{"image_id":42,"category_id":1,"bbox":[0,0,1,1],"score":0.5}])
    # clearing must retain meta until the next set_meta
    rs.clear()
    assert rs._data["meta"] == meta_before
    assert not rs.has_image(42)
    rs.close()

def test_result_store_ids_and_sha1(tmp_path):
    ds = tmp_path / "dataset"; ds.mkdir()
    rs = ResultStore(str(ds)); rs.open()
    rs.save_prediction(1, []); rs.save_prediction(2, [])
    assert rs.get_completed_image_ids() == {1,2}
    # sha1 on a non-existent file → None
    assert _sha1(str(tmp_path / "nope.txt")) is None
