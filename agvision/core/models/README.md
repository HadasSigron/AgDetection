# core/models — model loader & registry

This package centralizes model-loading responsibilities and backends.

## Loader registration
- Decorator-based registration:
  - `register_detector(kind)` — register detector loader (kind often a file suffix like `.onnx` or logical `simulate`)
  - `register_classifier(kind)` — same for classifiers
  - `register_segmenter(kind)` — same for segmenters

Files:
- `registry.py` — registry & loader resolution helpers.
- `__init__.py` — imports optional backends and registers known loaders.
- `onnx_detector.py`, `onnx_classifier.py` — ONNX loading adapters (optional).
- `torchscript.py` — TorchScript / scripted loader wrapper (optional).
- `simulate.py` — lightweight simulated loaders useful for tests/CI.

## Recommended loader API (loader function signature)
```py
def loader(cfg: Dict[str, Any]) -> object:
    """
    cfg keys (typical): model_path, weights, device, imgsz, conf_threshold, extra...
    Returns a backend wrapper instance exposing predict / predict_batch or detect.
    """
