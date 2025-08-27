from tools.minneapple_test_to_coco import parse_bbox, build_alias_map

def test_parse_bbox_and_alias_map():
    # parse_bbox
    assert parse_bbox("10 20 30 40") == [10.0, 20.0, 30.0, 40.0]
    assert parse_bbox("  0  0  1  2 ") == [0.0, 0.0, 1.0, 2.0]

    # build_alias_map
    cats = [{"id": 1, "name": "apple"}, {"id": 2, "name": "pear"}]
    aliases = {"APPLE": "apple", "Pyrus": "pear"}
    amap = build_alias_map(cats, aliases)
    assert amap["APPLE"] == 1
    assert amap["Pyrus"] == 2
