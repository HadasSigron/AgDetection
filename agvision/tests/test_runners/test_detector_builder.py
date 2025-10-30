# --- Detector Building/Loading Tests ---
"""
These tests cover detector building and loading functionality.
They test different configurations and error cases.
"""
import pytest
from unittest.mock import MagicMock, patch
from pathlib import Path
import tempfile

from agvision.core.config.schema import AppConfig, ModelFormat, TaskType, Domain
from agvision.core.runners.detector_runner import _build_detector, _dynamic_detector_from_script

# --- Test Fixtures ---

@pytest.fixture
def mock_registry_loader():
    """Mock the registry detector loader."""
    with patch("core.runners.detector_runner._registry_load_detector") as mock:
        # Configure mock to return a simple detector
        detector = MagicMock()
        detector.predict_batch.return_value = []  # Empty detections for testing
        mock.return_value = detector
        yield mock

@pytest.fixture
def sample_script_config():
    """Create a config for script-based detector."""
    return AppConfig(
        task=TaskType.detection,
        domain="plant_disease",
        benchmark_name="test_bench",
        model={
            "name": "test_model",
            "format": "script",
            "weights": None,
            "extra": {
                "script_path": "models/test_model.py",
                "entrypoint": "build_model"
            }
        },
        eval={
            "device": "cpu",
            "batch_size": 1,
            "metrics": ["mAP@0.5:0.95", "AR_all"],
            "params": {
                "iou_threshold": 0.45,
                "conf_threshold": 0.25,
                "metrics_strict": True
            }
        },
        dataset={
            "root": "/data",
            "kind": "coco_detection",
            "class_map": None
        }
    )

@pytest.fixture
def sample_registry_config():
    """Create a config for registry-based detector."""
    return AppConfig(
        task=TaskType.detection,
        domain="plant_disease",
        benchmark_name="test_bench",
        model={
            "name": "test_model",
            "format": "onnx",  # or other non-script format
            "weights": Path("models/weights.onnx"),
            "imgsz": 640,
            "extra": {}
        },
        eval={
            "device": "cpu",
            "batch_size": 1,
            "metrics": ["mAP@0.5:0.95", "AR_all"],
            "params": {
                "iou_threshold": 0.45,
                "conf_threshold": 0.25,
                "metrics_strict": True
            }
        },
        dataset={
            "root": "/data",
            "kind": "coco_detection",
            "class_map": None
        }
    )

# --- Test Cases ---

def test_build_detector_script_format(create_test_script, sample_script_config):
    """Test building detector from a script."""
    # Arrange
    script_content = """
def build_model(cfg):
    class SimpleDetector:
        def predict_batch(self, batch):
            return []
    return SimpleDetector()
"""
    script_path = create_test_script(script_content)
    
    # Update config with actual script path
    sample_script_config.model.extra["script_path"] = str(script_path)
    
    # Act
    detector = _build_detector(sample_script_config)
    
    # Assert
    assert hasattr(detector, "predict_batch"), "Detector should have predict_batch method"

def test_build_detector_registry(mock_registry_loader, sample_registry_config):
    """Test building detector from registry."""
    # Act
    detector = _build_detector(sample_registry_config)
    
    # Assert
    mock_registry_loader.assert_called_once()
    args = mock_registry_loader.call_args[0][0]  # Get first positional argument
    assert Path(args["model_path"]) == sample_registry_config.model.weights
    assert args["device"] == sample_registry_config.eval.device
    assert args["imgsz"] == 640
    assert args["conf_threshold"] == 0.25
    assert args["iou_threshold"] == 0.45

def test_build_detector_script_not_found(sample_script_config):
    """Test error when script file not found."""
    # Arrange
    sample_script_config.model.extra["script_path"] = str(Path("C:/") / "nonexistent.py")  # Use absolute path
    
    # Act/Assert
    with pytest.raises(FileNotFoundError):
        _build_detector(sample_script_config)

def test_build_detector_script_missing_entrypoint(tmp_path: Path, sample_script_config):
    """Test error when script doesn't have required entrypoint."""
    # Arrange
    script_content = """
# Empty script with no build function
"""
    script_path = tmp_path / "models" / "test_model.py"
    script_path.parent.mkdir(parents=True, exist_ok=True)
    script_path.write_text(script_content)
    sample_script_config.model.extra["script_path"] = str(script_path)
    
    # Act/Assert
    with pytest.raises(AttributeError):
        _build_detector(sample_script_config)

def test_build_detector_no_loader(sample_registry_config):
    """Test error when no suitable loader available."""
    # Arrange
    with patch("core.runners.detector_runner._registry_load_detector", None):
        # Act/Assert
        with pytest.raises(NotImplementedError, match="No detector loader for format="):
            _build_detector(sample_registry_config)

def test_build_detector_with_custom_params(mock_registry_loader, sample_registry_config):
    """Test building detector with custom parameters."""
    # Arrange
    sample_registry_config.eval.params = {
        "conf_threshold": 0.8,
        "iou_threshold": 0.9,
        "nms_iou": 0.7,  # Alternative name for iou_threshold
    }
    
    # Act
    detector = _build_detector(sample_registry_config)
    
    # Assert
    mock_registry_loader.assert_called_once()
    args = mock_registry_loader.call_args[0][0]
    assert args["conf_threshold"] == 0.8
    assert args["iou_threshold"] == 0.9  # Should use explicit iou_threshold

def test_dynamic_detector_script_error_handling(create_test_script, sample_script_config):
    """Test error handling in dynamic script loading."""
    # Arrange
    script_content = """
def build_model(cfg):
    raise ValueError("Test error")
"""
    script_path = create_test_script(script_content)
    sample_script_config.model.extra["script_path"] = str(script_path)
    
    # Act/Assert
    with pytest.raises(ValueError, match="Test error"):
        _build_detector(sample_script_config)