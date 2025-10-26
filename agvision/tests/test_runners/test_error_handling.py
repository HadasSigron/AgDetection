# # --- Error Handling and Edge Case Tests ---
# """
# These tests cover error handling and edge cases in the detector runner.
# They validate proper handling of various error conditions and invalid inputs.
# """
# import pytest
# from pathlib import Path
# from unittest.mock import MagicMock, patch
# import json

# from agvision.core.config.schema import AppConfig, ModelFormat
# from agvision.core.types.task import Task
# from agvision.core.types.runner_result import ensure_runner_result
# from agvision.core.types.domain import Domain
# from agvision.core.runners.detector_runner import (
#     DetectorRunner,
#     _normalize_class_map,
#     _build_detector,
#     _flush_batch,
#     _out_dir
# )

# # --- Fixtures ---

# @pytest.fixture
# def base_config():
#     """Create a base configuration for testing."""
#     return AppConfig(
#         task=Task.detection,
#         domain="plant_disease",
#         benchmark_name="test_bench",
#         model={
#             "name": "test_model",
#             "format": "script",
#             "weights": None,
#             "extra": {}
#         },
#         eval={
#             "device": "cpu",
#             "batch_size": 2,
#             "metrics": ["mAP@0.5:0.95", "AR_all"],
#             "params": {
#                 "iou_threshold": 0.45,
#                 "conf_threshold": 0.25,
#                 "metrics_strict": True
#             }
#         },
#         dataset={
#             "root": "/data",
#             "kind": "coco_detection",
#             "class_map": None
#         }
#     )

# @pytest.fixture
# def mock_dataset():
#     """Create a mock dataset for testing."""
#     ds = MagicMock()
#     ds.image_ids.return_value = [1, 2]
#     ds.iter_samples.return_value = [
#         {"id": 1, "image": "image1.jpg"},
#         {"id": 2, "image": "image2.jpg"}
#     ]
#     return ds

# # --- Error Handling Tests ---

# def test_invalid_model_format(mock_dataset, base_config):
#     """Test error handling for invalid model format."""
#     # Arrange
#     base_config.model.format = "invalid_format"  # type: ignore
    
#     # Act/Assert
#     with pytest.raises(RuntimeError, match="model_path is required"):
#         DetectorRunner().run(mock_dataset, base_config)

# def test_missing_predict_batch(mock_dataset, base_config):
#     """Test error when model doesn't implement required interface."""
#     # Arrange
#     invalid_detector = MagicMock()
#     # Remove predict_batch method
#     del invalid_detector.predict_batch
    
#     with patch("core.runners.detector_runner._build_detector") as mock_build:
#         mock_build.return_value = invalid_detector
        
#         # Act/Assert
#         with pytest.raises(TypeError, match="must implement predict_batch"):
#             DetectorRunner().run(mock_dataset, base_config)

# def test_detector_build_failure(mock_dataset, base_config):
#     """Test handling of detector build failures."""
#     # Arrange
#     with patch("core.runners.detector_runner._build_detector") as mock_build:
#         mock_build.side_effect = RuntimeError("Failed to load weights")
        
#         # Act/Assert
#         with pytest.raises(RuntimeError, match="Failed to load weights"):
#             DetectorRunner().run(mock_dataset, base_config)

# def test_invalid_detection_format(mock_dataset, base_config):
#     """Test handling of invalid detection format from model."""
#     # Arrange
#     mock_detector = MagicMock()
#     # Return invalid detection format (missing coordinates)
#     mock_detector.predict_batch.return_value = [[(0.9, 1)]]
    
#     with patch("core.runners.detector_runner._build_detector") as mock_build:
#         mock_build.return_value = mock_detector
        
#         # Act/Assert
#         with pytest.raises(ValueError, match="not enough values to unpack"):
#             DetectorRunner().run(mock_dataset, base_config)

# def test_dataset_iteration_error(base_config):
#     """Test handling of dataset iteration errors."""
#     # Arrange
#     mock_dataset = MagicMock()
#     mock_dataset.iter_samples.side_effect = Exception("Failed to load image")
    
#     # Act/Assert
#     with pytest.raises(Exception, match="Failed to load image"):
#         DetectorRunner().run(mock_dataset, base_config)

# def test_metric_computation_error(mock_dataset, base_config, tmp_path):
#     """Test handling of metric computation errors."""
#     # Arrange
#     base_config.paths.runs_root = str(tmp_path)
#     mock_detector = MagicMock()
#     mock_detector.predict_batch.return_value = [[(10, 20, 30, 40, 0.9, 1)]]
    
#     with patch("core.runners.detector_runner._build_detector") as mock_build, \
#          patch("core.runners.detector_runner.compute_metrics_from_config") as mock_metrics:
#         mock_build.return_value = mock_detector
#         mock_metrics.side_effect = ValueError("Invalid annotation format")
        
#         # Act/Assert
#         with pytest.raises(ValueError, match="Invalid annotation format"):
#             DetectorRunner().run(mock_dataset, base_config)

# # --- Edge Cases ---

# def test_empty_dataset(base_config, create_test_script):
#     """Test handling of empty dataset."""
#     # Arrange
#     mock_dataset = MagicMock()
#     mock_dataset.image_ids.return_value = []
#     mock_dataset.iter_samples.return_value = []
    
#     script_content = """
# def build(cfg):
#     class SimpleDetector:
#         def predict_batch(self, batch):
#             return []
#     return SimpleDetector()
# """
#     script_path = create_test_script(script_content)
#     base_config.model.extra = {"script_path": script_path}
    
#     # Act
#     result = DetectorRunner().run(mock_dataset, base_config)
    
#     # Assert
#     try:
#         ensure_runner_result(result)
#     except ValueError as e:
#         pytest.fail(f"Result is not a valid RunnerResult: {e}")
        
#     with open(result["artifacts"]["predictions_json"]) as f:
#         preds = json.load(f)
#     assert len(preds) == 0
#     assert "metrics" in result

# def test_all_invalid_detections(mock_dataset, base_config, tmp_path):
#     """Test handling when all model predictions are invalid."""
#     # Arrange
#     base_config.paths.runs_root = str(tmp_path)
#     base_config.model.extra = {"confidence_threshold": 0.5}  # Set minimum confidence threshold
    
#     mock_detector = MagicMock()
#     # All scores below threshold
#     mock_detector.predict_batch.return_value = [
#         [(10, 20, 30, 40, 0.1, 1)],  # Score below threshold
#         [(50, 60, 70, 80, 0.1, 2)]   # Score below threshold
#     ]
    
#     with patch("core.runners.detector_runner._build_detector") as mock_build:
#         mock_build.return_value = mock_detector
        
#         # Act
#         result = DetectorRunner().run(mock_dataset, base_config)
        
#         # Assert
#         with open(result["artifacts"]["predictions_json"]) as f:
#             preds = json.load(f)
            
#         # No detections should be included since all scores are below threshold
#         assert len(preds) == 0  # No valid detections
#         assert isinstance(result["metrics"], dict)  # Should still have metrics dict

# def test_invalid_class_mapping(mock_dataset, base_config):
#     """Test handling of invalid class mapping configuration."""
#     # Arrange
#     base_config.dataset.class_map = "invalid_map"
    
#     # Act/Assert
#     with pytest.raises(ValueError):
#         DetectorRunner().run(mock_dataset, base_config)

# def test_missing_metrics_config(mock_dataset, base_config):
#     """Test handling of missing metrics configuration."""
#     # Arrange
#     delattr(base_config.eval, "metrics")
    
#     # Act/Assert
#     with pytest.raises(AttributeError):
#         DetectorRunner().run(mock_dataset, base_config)

# def test_invalid_batch_size(mock_dataset, base_config):
#     """Test handling of invalid batch size."""
#     # Arrange
#     base_config.eval.batch_size = -1
    
#     # Act/Assert
#     with pytest.raises(ValueError):
#         DetectorRunner().run(mock_dataset, base_config)

# def test_corrupt_predictions_json(mock_dataset, base_config, tmp_path, create_test_script):
#     """Test handling of corrupt predictions.json file."""
#     # Arrange
#     base_config.paths.runs_root = str(tmp_path)
    
#     # Create a test script that will produce some detections
#     script_content = """
# def build(cfg):
#     class SimpleDetector:
#         def predict_batch(self, batch):
#             return [[(10, 20, 30, 40, 0.9, 1)]]
#     return SimpleDetector()
# """
#     script_path = create_test_script(script_content)
#     base_config.model.extra = {"script_path": script_path}
    
#     # Mock the file write to create corrupt JSON
#     with patch("builtins.open") as mock_open:
#         mock_file = MagicMock()
#         mock_file.write.side_effect = ["invalid json"]
#         mock_open.return_value.__enter__.return_value = mock_file
        
#         # Act/Assert
#         with pytest.raises(json.JSONDecodeError):
#             DetectorRunner().run(mock_dataset, base_config)

# # --- Resource Cleanup Tests ---

# def test_resource_cleanup_on_error(mock_dataset, base_config, tmp_path):
#     """Test proper resource cleanup when errors occur."""
#     # Arrange
#     base_config.paths.runs_root = str(tmp_path)
#     mock_detector = MagicMock()
#     mock_detector.predict_batch.side_effect = Exception("Prediction failed")
    
#     with patch("core.runners.detector_runner._build_detector") as mock_build:
#         mock_build.return_value = mock_detector
        
#         # Act/Assert
#         with pytest.raises(Exception):
#             DetectorRunner().run(mock_dataset, base_config)
        
#         # Verify temporary files are cleaned up
#         temp_files = list(tmp_path.glob("**/temp_*"))
#         assert len(temp_files) == 0, "Temporary files should be cleaned up"

# def test_partial_results_handling(mock_dataset, base_config, tmp_path):
#     """Test handling of partial results when processing is interrupted."""
#     # Arrange
#     base_config.paths.runs_root = str(tmp_path)
#     base_config.eval.batch_size = 1  # Process one image at a time
    
#     # Set up mock dataset with multiple images
#     mock_dataset.image_ids.return_value = [1, 2]
#     mock_dataset.iter_samples.return_value = [
#         ({"image": "img1"}, {"id": 1}),
#         ({"image": "img2"}, {"id": 2})
#     ]
    
#     # Create a detector that succeeds for first image but fails for second
#     mock_detector = MagicMock()
#     def predict_side_effect(batch):
#         if batch[0]["image"] == "img1":
#             return [[(10, 20, 30, 40, 0.9, 1)]]
#         raise Exception("Failed processing batch 2")
    
#     mock_detector.predict_batch.side_effect = predict_side_effect
    
#     with patch("core.runners.detector_runner._build_detector") as mock_build:
#         mock_build.return_value = mock_detector
        
#         # Act/Assert
#         try:
#             DetectorRunner().run(mock_dataset, base_config)
#             pytest.fail("Should have raised an exception")
#         except Exception as e:
#             assert str(e) == "Failed processing batch 2"
            
#             # Verify that predictions.json exists and contains the first result
#             preds_file = list(tmp_path.glob("**/predictions.json"))[0]
#             assert preds_file.exists()
#             with open(preds_file) as f:
#                 preds = json.load(f)
#                 assert len(preds) == 1
#                 assert preds[0]["image_id"] == 1
#                 assert preds[0]["score"] == 0.9        # Verify partial results were saved
#         pred_files = list(tmp_path.glob("**/predictions.json"))
#         assert len(pred_files) == 1, "Partial predictions should be saved"
#         with open(pred_files[0]) as f:
#             preds = json.load(f)
#         assert len(preds) == 1, "Should contain the successful detection"