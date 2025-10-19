# AgVision

Unified client-server application for Detection / Segmentation / Classification with a shared core.

## Architecture

- **Core Engine**: Shared runners, datasets, models, and metrics
- **FastAPI Server**: REST API for remote evaluation execution
- **PyQt Client**: Desktop UI with server integration
- **Automatic Mode**: Tries server first, falls back to local seamlessly

## Components

- **Runner interface** + task-specific runners (Classification, Detection, Segmentation)
- **Dataset adapters** (COCO/VOC/YOLO/Classification folder structures)
- **Two-screen desktop UI** (Task selection; Domains & Runner configuration)
- **API client** with automatic server detection and fallback
- **Incremental evaluation** and reporting

> All code docstrings are in English by project convention.

## Usage Modes

### 1. Server Mode (Recommended)
When server is running, evaluations execute on the server:
```bash
# Start server
python start_server.py

# Start client (automatically detects server)
python -m agvision.ui.app
```

### 2. Local Mode
Traditional mode - evaluations run locally:
```bash
# Start client without server
python -m agvision.ui.app
# Use Settings panel to select "Local evaluation"
```

### 3. API Direct Usage
Programmatic server access:
```python
from agvision.ui.api.client import create_api_client

client = create_api_client()
result = client.run_evaluation({"task": {"type": "classification"}, ...})
```

## Runners — Usage

### Classification Runner — Quick Start

```python
from core.runners.registry import get_runner
from core.datasets.classification_folder import ClassificationFolder

# Dataset adapter (ImageFolder-like):
ds = ClassificationFolder(root_dir="D:/data/P2/flowers")

# Config — choose one of three modes:
cfg = {
  "domain": "P2",
  "benchmark_id": "flowers_v1",
  # 1) Simulation (quick check):
  "simulate": True,
  # 2) Or a real model (TorchScript):
  # "model_path": "D:/weights/resnet50_scripted.pt",
  "batch_size": 16,
  "imgsz": 224,
  "device": "cpu",
}

class Cancel:
    def is_set(self): return False

runner = get_runner("Classification")
metrics, artifacts = runner.run(ds, cfg, Cancel())
print(metrics)
print(artifacts)
