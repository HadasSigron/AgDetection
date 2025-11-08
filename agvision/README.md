# AgVision - Large Scale Multi-Client Architecture

**Professional ML evaluation system with load balancing and high-concurrency support**

## 🚀 Quick Start

```bash
docker-compose up --build -d
```

**Verify system:**
```bash
curl http://localhost/api/v1/health
```

**Services:**
- **API**: http://localhost/api/v1/health
- **Monitoring**: http://localhost/flower/
- **Load Balancer**: http://localhost:8080/nginx_status

**Load Testing:**
```bash
cd load_tests
npm install -g artillery
artillery run load_test_config.yml
```

**Stop system:**
```bash
docker-compose down
```

---

## AgVision Core Library

Internal library documentation for developers using AgVision programmatically.

## Architecture

The AgVision core library provides:

- **Runner Interface**: Task-specific runners (Classification, Detection, Segmentation)
- **Dataset Adapters**: Support for COCO/VOC/YOLO/Classification folder structures  
- **Model Registry**: Automatic model detection and loading
- **Metrics Engine**: Evaluation metrics and reporting
- **API Client**: Programmatic server access

## Components

- **Runners**: Execute evaluation tasks with unified interface
- **Datasets**: Adapt various dataset formats to common interface
- **Models**: Load and manage ML models (ONNX, TorchScript, YOLO)
- **Metrics**: Calculate task-specific performance metrics
- **Background Workers**: Handle long-running evaluation tasks

## Programmatic Usage

### API Client

```python
from agvision.ui.api.client import create_api_client

# Create client (auto-detects server)
client = create_api_client()

# Run evaluation
result = client.run_evaluation({
    "task": {"type": "classification"},
    "model_path": "path/to/model.pt",
    "dataset": {"root_dir": "path/to/dataset"},
    "config": {"batch_size": 16, "device": "cpu"}
})

print(result.metrics)
```

### Direct Runner Usage

#### Classification Runner

```python
from agvision.core.runners.registry import get_runner
from agvision.core.datasets.classification_folder import ClassificationFolder

# Dataset adapter (ImageFolder-like)
dataset = ClassificationFolder(root_dir="path/to/dataset")

# Configuration
config = {
    "domain": "P2",
    "benchmark_id": "flowers_v1",
    # Simulation mode for quick testing
    "simulate": True,
    # Or real model
    # "model_path": "path/to/model.pt",
    "batch_size": 16,
    "imgsz": 224,
    "device": "cpu"
}

# Cancellation token
class CancelToken:
    def is_set(self): return False

# Run evaluation
runner = get_runner("Classification")
metrics, artifacts = runner.run(dataset, config, CancelToken())

print(f"Accuracy: {metrics['accuracy']:.3f}")
print(f"Results saved to: {artifacts['results_path']}")
```

#### Detection Runner

```python
from agvision.core.runners.registry import get_runner
from agvision.core.datasets.coco_detection import CocoDetection

# COCO dataset adapter
dataset = CocoDetection(
    root_dir="path/to/coco",
    annotation_file="annotations/instances_val2017.json"
)

config = {
    "domain": "detection",
    "benchmark_id": "coco_val",
    "model_path": "yolov8n.pt",
    "batch_size": 8,
    "imgsz": 640,
    "device": "cuda",
    "conf_threshold": 0.25,
    "iou_threshold": 0.45
}

runner = get_runner("Detection")
metrics, artifacts = runner.run(dataset, config, CancelToken())

print(f"mAP@0.5: {metrics['map_50']:.3f}")
print(f"mAP@0.5:0.95: {metrics['map']:.3f}")
```

#### Segmentation Runner

```python
from agvision.core.runners.registry import get_runner
from agvision.core.datasets.masks_segmentation import MasksSegmentation

# Masks dataset adapter  
dataset = MasksSegmentation(
    images_dir="path/to/images",
    masks_dir="path/to/masks"
)

config = {
    "domain": "segmentation", 
    "benchmark_id": "custom_seg",
    "model_path": "yolov8n-seg.pt",
    "batch_size": 4,
    "imgsz": 640,
    "device": "cuda"
}

runner = get_runner("Segmentation")  
metrics, artifacts = runner.run(dataset, config, CancelToken())

print(f"Mean IoU: {metrics['mean_iou']:.3f}")
print(f"Pixel Accuracy: {metrics['pixel_accuracy']:.3f}")
```

## Dataset Adapters

### Supported Formats

- **Classification**: ImageFolder structure with class subdirectories
- **Detection**: COCO JSON, Pascal VOC XML, YOLO TXT annotations
- **Segmentation**: Binary masks, COCO segmentation, polygon annotations

### Custom Dataset Adapter

```python
from agvision.core.datasets.base import BaseDataset

class CustomDataset(BaseDataset):
    def __init__(self, data_path):
        self.data_path = data_path
        
    def __len__(self):
        return len(self.samples)
        
    def __getitem__(self, idx):
        # Return (image, target) tuple
        pass
        
    def get_classes(self):
        # Return list of class names
        pass
```

## Model Registry

Models are automatically detected and loaded based on file extension:

```python
from agvision.core.models.registry import get_model_loader

# Auto-detect model type
loader = get_model_loader("model.onnx")  # -> ONNXDetector
loader = get_model_loader("model.pt")    # -> TorchScriptModel  
loader = get_model_loader("yolo.pt")     # -> YOLOModel

model = loader.load("path/to/model")
predictions = model.predict(images)
```

## Configuration System

```python
from agvision.core.config.schema import AppConfig

# Load configuration
config = AppConfig.from_yaml("configs/app.yaml")

# Access settings
print(config.server.host)
print(config.server.port)
print(config.evaluation.batch_size)
```

---

> For setup instructions and user guide, see the main [README.md](../README.md)

> All code docstrings are in English by project convention.
