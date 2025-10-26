# Logging Guide - AgVision Project

## New Logging System with Loguru

The project has been migrated to a comprehensive logging system using Loguru. All print statements have been replaced with structured logging.

## Basic Usage

```python
from agvision.core.logging_config import get_logger

# Create a logger with custom name
logger = get_logger("my_module")

# Use the logger
logger.info("This is an info message")
logger.warning("This is a warning") 
logger.error("This is an error")
logger.debug("This is debug info")
```

## Topic-Based Log Separation

The system automatically separates logs into different files:

### Main Log Files:
- **`logs/app.log`** - All general application logs
- **`logs/models.log`** - Model loading and registry logs
- **`logs/scripts.log`** - All script execution logs
- **`logs/runners.log`** - Runner and evaluation logs
- **`logs/datasets.log`** - Dataset processing logs
- **`logs/errors.log`** - Critical errors only

### Advanced Features:
- **Automatic rotation** - Files split when they get too large
- **Compression** - Old files are compressed to save space
- **Automatic cleanup** - Old files are automatically deleted
- **Colored console** - Colorized messages in terminal

## How Topic-Based Filtering Works

The logger automatically identifies module type by name:

```python
# Goes to models.log
logger = get_logger("models.classifier") 
logger = get_logger("models.registry")

# Goes to scripts.log  
logger = get_logger("scripts.export_onnx")

# Goes to runners.log
logger = get_logger("runner.segmentation")
logger = get_logger("eval.metrics")

# Goes to datasets.log
logger = get_logger("dataset.coco")
```

## Usage Examples

### Instead of regular print:
```python
# Before
print("Processing image:", image_path)

# After  
logger.info(f"Processing image: {image_path}")
```

### Error handling:
```python
try:
    model = load_model(path)
    logger.info(f"Model loaded successfully: {path}")
except Exception as e:
    logger.error(f"Failed to load model {path}: {e}")
```

### Warning messages:
```python
if not os.path.exists(config_file):
    logger.warning(f"Config file not found: {config_file}, using defaults")
```

## Advanced Configuration

You can modify logging levels or other settings in `core/logging_config.py`.

## Log File Location

All logs are saved in the `logs/` directory at the project root.
