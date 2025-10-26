# --- Main Runner Tests ---
"""
These tests cover the main functionality of the DetectorRunner class.
They validate the complete workflow including initialization, inference,
and metric computation.
"""
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch
import json
import tempfile
import shutil

from agvision.core.config.schema import AppConfig, ModelFormat, TaskType, Domain
from agvision.core.runners.detector_runner import DetectorRunner, _build_detector
from agvision.core.types.runner_result import RunnerResult, ensure_runner_result

# --- Test Fixtures ---

@pytest.fixture
def mock_dataset():
    """Create a mock dataset with required methods."""
    ds = MagicMock()
    ds.image_ids.return_value = [1, 2]
    ds.iter_samples.return_value = [
        {"id": 1, "image": "image1.jpg"},
        {"id": 2, "image": "image2.jpg"}
    ]
    return ds

@pytest.fixture
def mock_metrics():
    """Create mock metrics for testing."""
    return {
        "mAP@0.5:0.95": 0.45,
        "AP@0.5": 0.75,
        "AP@0.75": 0.50,
        "AR_all": 0.80
    }

@pytest.fixture
def base_config():
    """Create a base configuration for testing."""
    return AppConfig(
        task=TaskType.detection,
        domain="plant_disease",
        benchmark_name="test_bench",
        model={
            "name": "test_model",
            "format": "script",
            "weights": None,
            "extra": {}
        },
        eval={
            "device": "cpu",
            "batch_size": 2,
            "metrics": ["mAP@0.5:0.95", "AR_all"],
            "params": {
                "iou_threshold": 0.45,
                "conf_threshold": 0.25,
                "metrics_strict": True
            }
        },
        paths={
            "runs_root": str(Path.cwd() / "runs")
        },
        dataset={
            "root": "/data",
            "kind": "coco_detection",
            "class_map": None
        }
    )

@pytest.fixture
def mock_detector():
    """Create a mock detector for testing."""
    detector = MagicMock()
    detector.predict_batch.return_value = [
        [(10, 20, 30, 40, 0.9, 1)],
        [(50, 60, 70, 80, 0.8, 2)]
    ]
    return detector

# --- Test Cases ---

@patch("core.runners.detector_runner.compute_metrics_from_config")
@patch("core.runners.detector_runner._build_detector")
def test_runner_full_flow(mock_build_detector, mock_compute_metrics,
                         mock_detector, mock_dataset, mock_metrics, base_config,
                         tmp_path):
    """Test complete runner workflow with inference and metric computation."""
    # Arrange
    mock_build_detector.return_value = mock_detector
    mock_compute_metrics.return_value = mock_metrics
    base_config.paths.runs_root = str(tmp_path)
    
    # Act
    runner = DetectorRunner()
    result = runner.run(mock_dataset, base_config)
    
    # Assert
    try:
        ensure_runner_result(result)
    except ValueError as e:
        pytest.fail(f"Result is not a valid RunnerResult: {e}")

    assert result.metrics == mock_metrics
    assert "predictions_json" in result.artifacts
    assert Path(result.artifacts["predictions_json"]).exists()
    
    # Verify the predictions file content
    with open(result.artifacts["predictions_json"]) as f:
        preds = json.load(f)
    assert len(preds) == 2  # One detection per image
    assert all(isinstance(p["score"], float) for p in preds)
    assert all(isinstance(p["category_id"], int) for p in preds)
    assert all(len(p["bbox"]) == 4 for p in preds)

@patch("core.runners.detector_runner.compute_metrics_from_config")
def test_runner_eval_only(mock_compute_metrics, mock_metrics, mock_dataset, base_config, tmp_path):
    """Test evaluation-only mode using provided predictions."""
    # Arrange
    base_config.paths.runs_root = str(tmp_path)
    preds = [
        {"image_id": 1, "category_id": 1, "bbox": [10, 20, 30, 40], "score": 0.9},
        {"image_id": 2, "category_id": 2, "bbox": [50, 60, 70, 80], "score": 0.8}
    ]
    preds_path = tmp_path / "input_predictions.json"
    with open(preds_path, "w") as f:
        json.dump(preds, f)
    
    base_config.eval.params["predictions_json"] = str(preds_path)
    mock_compute_metrics.return_value = mock_metrics
    
    # Act
    runner = DetectorRunner()
    result = runner.run(mock_dataset, base_config)
    
    # Assert
    try:
        ensure_runner_result(result)
    except ValueError as e:
        pytest.fail(f"Result is not a valid RunnerResult: {e}")
    assert result.metrics == mock_metrics
    assert Path(result.artifacts["predictions_json"]).exists()
    # Verify predictions are copied/preserved
    with open(result.artifacts["predictions_json"]) as f:
        saved_preds = json.load(f)
    assert saved_preds == preds

def test_runner_with_class_mapping(mock_dataset, base_config, tmp_path):
    """Test runner with class mapping configuration."""
    # Arrange
    base_config.paths.runs_root = str(tmp_path)
    base_config.dataset.class_map = {1: 10, 2: 20}  # Map model classes to dataset categories
    
    # Set up mock dataset with corresponding metadata
    mock_dataset.image_ids.return_value = [1, 2]
    mock_dataset.iter_samples.return_value = [
        ({"image": "img1"}, {"id": 1, "height": 100, "width": 100}),
        ({"image": "img2"}, {"id": 2, "height": 100, "width": 100})
    ]
    
    mock_detector = MagicMock()
    mock_detector.predict_batch.return_value = [
        [(10, 20, 30, 40, 0.9, 1)],  # Class 1 should map to 10
        [(50, 60, 70, 80, 0.8, 2)]   # Class 2 should map to 20
    ]
    
    with patch("core.runners.detector_runner._build_detector") as mock_build:
        mock_build.return_value = mock_detector
        
        # Act
        runner = DetectorRunner()
        result = runner.run(mock_dataset, base_config)
        
        # Assert
        with open(result.artifacts["predictions_json"]) as f:
            preds = json.load(f)
        
        # Verify class mapping
        assert len(preds) == 2
        assert preds[0]["image_id"] == 1
        assert preds[0]["category_id"] == 10  # Mapped from class 1
        assert preds[1]["image_id"] == 2
        assert preds[1]["category_id"] == 20  # Mapped from class 2
        
        # Verify detection format
        for pred in preds:
            assert "bbox" in pred
            assert len(pred["bbox"]) == 4
            assert "score" in pred
            assert isinstance(pred["score"], float)
            assert 0 <= pred["score"] <= 1

@patch("core.runners.detector_runner.compute_metrics_from_config")
@patch("core.runners.detector_runner._build_detector")
def test_runner_batch_processing(mock_build_detector, mock_compute_metrics,
                               mock_detector, mock_dataset, mock_metrics, base_config,
                               tmp_path):
    """Test batch processing behavior."""
    # Arrange
    mock_build_detector.return_value = mock_detector
    mock_compute_metrics.return_value = mock_metrics
    base_config.paths.runs_root = str(tmp_path)
    base_config.eval.batch_size = 2  # Process two images at a time
    
    # Act
    runner = DetectorRunner()
    result = runner.run(mock_dataset, base_config)
    
    # Assert
    # Verify batch size was respected
    call_args_list = mock_detector.predict_batch.call_args_list
    assert all(len(args[0][0]) <= 2 for args in call_args_list)  # All batches ≤ 2 images

@patch("core.runners.detector_runner._build_detector")
def test_runner_early_cancellation(mock_build_detector, mock_detector, mock_dataset, base_config, tmp_path):
    """Test early cancellation of processing."""
    # Arrange
    mock_build_detector.return_value = mock_detector
    base_config.paths.runs_root = str(tmp_path)
    
    cancel_token = MagicMock()
    cancel_token.is_set.side_effect = [False, True]  # Cancel after first batch
    
    # Act
    runner = DetectorRunner()
    result = runner.run(mock_dataset, base_config, cancel_token)
    
    # Assert
    assert mock_detector.predict_batch.call_count <= 1  # Should stop after first batch
    assert "predictions_json" in result.artifacts  # Should still save partial results
    assert Path(result.artifacts["predictions_json"]).exists()

def test_runner_artifact_structure(mock_dataset, base_config, tmp_path):
    """Test the structure and organization of output artifacts."""
    # Arrange
    base_config.paths.runs_root = str(tmp_path)
    mock_detector = MagicMock()
    mock_detector.predict_batch.return_value = [[(10, 20, 30, 40, 0.9, 1)]]
    
    with patch("core.runners.detector_runner._build_detector") as mock_build:
        mock_build.return_value = mock_detector
        
        # Act
        runner = DetectorRunner()
        result = runner.run(mock_dataset, base_config)
        
        # Assert
        run_dir = Path(result.artifacts["run_dir"])
        assert run_dir.exists()
        assert (run_dir / "predictions.json").exists()
        assert (run_dir / "summary.json").exists()
        # Check summary.json structure
        with open(run_dir / "summary.json") as f:
            summary = json.load(f)
        assert "task" in summary
        assert summary["task"] == str(base_config.task)  # Verify task is correctly set
        assert "domain" in summary
        assert "metrics" in summary