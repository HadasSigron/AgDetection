# agvision — AgDetection evaluation & benchmarking

One-line: Lightweight evaluation & benchmarking tool for vision models in agricultural domains (detection / classification / segmentation).

## Quick overview

`agvision` provides:
- A modular runner architecture for evaluating detectors, classifiers and segmenters.
- Dataset adapters (COCO, VOC, YOLO, ImageFolder-like).
- Pluggable model loader registry (ONNX, TorchScript, script plugins).
- UI (PyQt) for launching runs, monitoring progress and viewing metrics.
- Tools for conversion (ONNX), storing runs and incremental evaluation.

This repository is organized by responsibility (see `docs/` for architecture).

## Quick start (developer)

Assumes a Python 3.10+ virtualenv and `pyproject.toml` in repo root.

```bash
python -m venv .venv
source .venv/bin/activate        # or .venv\Scripts\activate on Windows
pip install -e .                 # installs from pyproject.toml
# run tests
pytest -q
# run UI (desktop)
python -m ui.app
