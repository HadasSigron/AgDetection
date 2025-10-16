-- Insert Apple COCO benchmark
INSERT INTO benchmarks (
    name,
    task,
    domain,
    path,
    dataset_kind,
    metadata
) VALUES (
    'Apple-MinneApple-COCO-detection',          -- name
    'detection',                                -- task
    'fruits',                                   -- domain
    'configs/benchmarks/detection/benchmark.apple.coco.yaml',  -- path
    'coco_detection',                          -- dataset_kind
    '{
        "dataset": {
            "root": "C:/data/detection/",
            "split": "test",
            "img_dir": "images",
            "ann_file": "annotations.json",
            "class_map": {"0": 47}
        },
        "eval": {
            "batch_size": 8,
            "num_workers": 4,
            "device": "auto",
            "mixed_precision": false,
            "seed": 42
        }
    }'::jsonb                                  -- metadata
);