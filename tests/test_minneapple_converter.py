from tools.minneapple_test_to_coco import parse_bbox, build_alias_map, extract_items_from_gt

def test_parse_bbox_variants():
    assert parse_bbox([1,2,3,4]) == [1.0,2.0,3.0,4.0]
    assert parse_bbox({"x":1,"y":2,"w":3,"h":4}) == [1.0,2.0,3.0,4.0]
    assert parse_bbox({"xmin":1,"ymin":2,"xmax":6,"ymax":7}) == [1.0,2.0,5.0,5.0]
    assert parse_bbox({"bbox":[1,2,3,4]}) == [1.0,2.0,3.0,4.0]
    assert parse_bbox(None) is None

def test_build_alias_map_and_extract():
    image_names = {"000123.jpg", "foo.png"}
    mapping = {"000123": "000123.jpg", "bar": "foo.png"}
    alias = build_alias_map(mapping, image_names)
    # both keys should map toward the existing names
    assert alias.get("000123") == "000123.jpg"
    assert alias.get("bar") == "foo.png"

    gt = [
        {"file_name":"000123.jpg", "bbox":[0,0,1,1]},
        {"image":"foo.png", "bbox":[0,0,2,2]},
        {"id":"000123", "bbox":[1,1,2,2]},  # grouped under same key by extractor
    ]
    items = extract_items_from_gt(gt)
    keys = {k for k,_ in items}
    assert "000123.jpg" in "".join(keys) or "000123" in "".join(keys)
