# core — core logic overview

This package hosts the app core: dataset adapters, runners, models, metrics and evaluation.

## Subpackages

- `core/datasets/`  
  - Adapters for `classification_folder`, `coco_detection`, `yolo_detection`, `masks_segmentation`.  
  - Adapter contract: each adapter exposes `iter_samples()`, `class_names()`, `image_count()`, `describe()`.

- `core/runners/`  
  - Runner implementations for each TaskType: `ClassifierRunner`, `DetectorRunner`, `SegmenterRunner`.  
  - Runner contract: `run(dataset, cfg, cancel_token) -> RunnerResult`.

- `core/models/`  
  - Model loader registry & adapters (onnx / torchscript / custom script plugins).

- `core/metrics/`  
  - Centralized metric functions for classification/detection/segmentation.

- `core/eval/`  
  - Reporter & store helpers (artifact saving, run dir creation, incremental evaluation).

- `core/background/`  
  - Thread pool integration and cooperative cancellation.

## Developer notes
- Keep `RunnerResult` stable: `{"metrics": Dict[str,float], "artifacts": Dict[str,str]}`.
- Avoid prints; use `logging` and raise clear exceptions for missing dependencies.
- Tests for core live under `tests/test_runners/`, `tests/test_datasets/`, `tests/test_metrics/`.
