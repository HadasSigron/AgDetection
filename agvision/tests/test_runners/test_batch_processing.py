# --- Batch Processing Tests ---
"""
These tests cover batch processing functionality.
They validate the behavior of _flush_batch and related functions.
"""
import pytest
from unittest.mock import MagicMock, patch
from typing import Dict, List, Any

from agvision.core.runners.detector_runner import _flush_batch

# --- Test Fixtures ---

@pytest.fixture
def sample_batch():
    """Create a sample batch of images."""
    return [
        {"id": 1, "image": "image1.jpg"},
        {"id": 2, "image": "image2.jpg"}
    ]

@pytest.fixture
def sample_metas():
    """Create sample metadata for batch images."""
    return [
        {"id": 1},
        {"id": 2}
    ]

@pytest.fixture
def mock_model():
    """Create a mock model with predict_batch method."""
    model = MagicMock()
    # Each image gets two detections
    model.predict_batch.return_value = [
        [
            (10, 20, 30, 40, 0.9, 1),  # x1, y1, x2, y2, score, class_id
            (50, 60, 70, 80, 0.8, 2)
        ],
        [
            (15, 25, 35, 45, 0.95, 1),
            (55, 65, 75, 85, 0.85, 2)
        ]
    ]
    return model

# --- Test Cases ---

def test_flush_batch_basic(sample_batch, sample_metas, mock_model):
    """Test basic batch processing without class mapping."""
    # Arrange
    output: List[Dict[str, Any]] = []
    
    # Act
    _flush_batch(mock_model, sample_batch, sample_metas, output)
    
    # Assert
    assert len(output) == 4, "Should have 4 detections (2 per image)"
    
    # Check first image detections
    assert output[0]["image_id"] == 1
    assert output[0]["category_id"] == 1
    assert output[0]["score"] == 0.9
    assert output[0]["bbox"] == [10.0, 20.0, 20.0, 20.0]  # [x1, y1, w, h]
    
    assert output[1]["image_id"] == 1
    assert output[1]["category_id"] == 2
    assert output[1]["score"] == 0.8
    assert output[1]["bbox"] == [50.0, 60.0, 20.0, 20.0]
    
    # Check second image detections
    assert output[2]["image_id"] == 2
    assert output[2]["category_id"] == 1
    assert output[2]["score"] == 0.95
    assert output[2]["bbox"] == [15.0, 25.0, 20.0, 20.0]
    
    assert output[3]["image_id"] == 2
    assert output[3]["category_id"] == 2
    assert output[3]["score"] == 0.85
    assert output[3]["bbox"] == [55.0, 65.0, 20.0, 20.0]

def test_flush_batch_with_class_mapping(sample_batch, sample_metas, mock_model):
    """Test batch processing with class mapping."""
    # Arrange
    output: List[Dict[str, Any]] = []
    model_to_dataset = {1: 10, 2: 20}  # Map model classes to dataset categories
    
    # Act
    _flush_batch(mock_model, sample_batch, sample_metas, output, model_to_dataset_cls=model_to_dataset)
    
    # Assert
    assert len(output) == 4, "Should have 4 detections (2 per image)"
    
    # Verify class mapping
    assert output[0]["category_id"] == 10, "Model class 1 should map to dataset category 10"
    assert output[1]["category_id"] == 20, "Model class 2 should map to dataset category 20"
    assert output[2]["category_id"] == 10
    assert output[3]["category_id"] == 20

def test_flush_batch_empty_detections(sample_batch, sample_metas):
    """Test batch processing with no detections."""
    # Arrange
    mock_model = MagicMock()
    mock_model.predict_batch.return_value = [[], []]  # No detections for any image
    output: List[Dict[str, Any]] = []
    
    # Act
    _flush_batch(mock_model, sample_batch, sample_metas, output)
    
    # Assert
    assert len(output) == 0, "Should have no detections in output"

def test_flush_batch_single_image():
    """Test batch processing with a single image."""
    # Arrange
    mock_model = MagicMock()
    mock_model.predict_batch.return_value = [[(10, 20, 30, 40, 0.9, 1)]]
    batch = [{"id": 1, "image": "image1.jpg"}]
    metas = [{"id": 1}]
    output: List[Dict[str, Any]] = []
    
    # Act
    _flush_batch(mock_model, batch, metas, output)
    
    # Assert
    assert len(output) == 1, "Should have one detection"
    det = output[0]
    assert det["image_id"] == 1
    assert det["category_id"] == 1
    assert det["score"] == 0.9
    assert det["bbox"] == [10.0, 20.0, 20.0, 20.0]

def test_flush_batch_numeric_types():
    """Test batch processing handles different numeric types correctly."""
    # Arrange
    mock_model = MagicMock()
    # Mix of int, float for coordinates/scores
    mock_model.predict_batch.return_value = [[(10, 20.5, 30, 40.5, 0.9, 1)]]
    batch = [{"id": 1, "image": "image1.jpg"}]
    metas = [{"id": 1}]
    output: List[Dict[str, Any]] = []
    
    # Act
    _flush_batch(mock_model, batch, metas, output)
    
    # Assert
    det = output[0]
    # All values should be floats in output
    assert all(isinstance(x, float) for x in det["bbox"])
    assert isinstance(det["score"], float)

def test_flush_batch_invalid_detections():
    """Test batch processing with invalid detection format."""
    # Arrange
    mock_model = MagicMock()
    # Invalid tuple length
    mock_model.predict_batch.return_value = [[(10, 20, 30)]]
    batch = [{"id": 1, "image": "image1.jpg"}]
    metas = [{"id": 1}]
    output: List[Dict[str, Any]] = []
    
    # Act/Assert
    with pytest.raises(ValueError):
        _flush_batch(mock_model, batch, metas, output)

def test_flush_batch_error_handling():
    """Test error handling in batch processing."""
    # Arrange
    mock_model = MagicMock()
    mock_model.predict_batch.side_effect = RuntimeError("Model prediction failed")
    batch = [{"id": 1, "image": "image1.jpg"}]
    metas = [{"id": 1}]
    output: List[Dict[str, Any]] = []
    
    # Act/Assert
    with pytest.raises(RuntimeError):
        _flush_batch(mock_model, batch, metas, output)
    assert len(output) == 0, "No partial results should be saved on error"