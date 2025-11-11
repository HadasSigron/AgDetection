"""Tests for the Model Registry."""
from __future__ import annotations

import json
import pytest
from pathlib import Path

from agvision.core.config.schema import TaskType, Domain, ModelFormat
from agvision.core.db.client import DBClient
from agvision.core.registry.models import ModelRegistry

@pytest.fixture
def db_client():
    """Create a DB client connected to test database."""
    return DBClient("postgresql://agvision:agvision123@localhost:5432/agvision_test")

@pytest.fixture
def registry(db_client):
    """Create a ModelRegistry instance with test DB."""
    return ModelRegistry(db_client)

@pytest.fixture
def dummy_model_path(tmp_path):
    """Create a dummy model file."""
    model_path = tmp_path / "model.onnx"
    model_path.write_bytes(b"DUMMY MODEL")
    return model_path

def test_register_model(registry, dummy_model_path):
    """Test basic model registration."""
    model_id = registry.register_model(
        name="test_model",
        format=ModelFormat.onnx,
        task=TaskType.classification,
        domain=Domain.plant_disease,
        weights_path=dummy_model_path,
        num_classes=10,
        config={"input_size": 224}
    )
    
    assert model_id > 0
    
    # Verify we can retrieve it
    model = registry.get_model(model_id)
    assert model is not None
    assert model["name"] == "test_model"
    assert model["format"] == ModelFormat.onnx.value
    assert model["task"] == TaskType.classification.value
    assert model["domain"] == Domain.plant_disease.value
    assert Path(model["weights_path"]) == dummy_model_path
    assert model["num_classes"] == 10
    assert model["config"]["input_size"] == 224

def test_list_models_with_filters(registry, dummy_model_path):
    """Test listing models with various filters."""
    # Add some test models
    registry.register_model(
        name="model1",
        format=ModelFormat.onnx,
        task=TaskType.classification,
        domain=Domain.plant_disease,
        weights_path=dummy_model_path
    )
    
    registry.register_model(
        name="model2",
        format=ModelFormat.tensorrt,
        task=TaskType.detection,
        domain=Domain.plant_disease,
        weights_path=dummy_model_path
    )
    
    # Test filtering by task
    models = registry.list_models(task=TaskType.classification)
    assert len(models) == 1
    assert models[0]["name"] == "model1"
    
    # Test filtering by format
    models = registry.list_models(format=ModelFormat.tensorrt)
    assert len(models) == 1
    assert models[0]["name"] == "model2"
    
    # Test filtering by domain
    models = registry.list_models(domain=Domain.plant_disease)
    assert len(models) == 2

def test_update_model(registry, dummy_model_path, tmp_path):
    """Test updating model weights and config."""
    model_id = registry.register_model(
        name="update_test",
        format=ModelFormat.onnx,
        task=TaskType.classification,
        domain=Domain.plant_disease,
        weights_path=dummy_model_path,
        config={"input_size": 224}
    )
    
    # Create new weights file
    new_weights = tmp_path / "new_model.onnx"
    new_weights.write_bytes(b"NEW MODEL")
    
    # Update weights and config
    success = registry.update_model(
        model_id,
        weights_path=new_weights,
        config={"input_size": 256}
    )
    assert success
    
    # Verify updates
    model = registry.get_model(model_id)
    assert Path(model["weights_path"]) == new_weights
    assert model["config"]["input_size"] == 256

def test_delete_model(registry, dummy_model_path):
    """Test deleting a model."""
    model_id = registry.register_model(
        name="delete_test",
        format=ModelFormat.onnx,
        task=TaskType.classification,
        domain=Domain.plant_disease,
        weights_path=dummy_model_path
    )
    
    # Verify deletion
    assert registry.delete_model(model_id)
    assert registry.get_model(model_id) is None
    
    # Verify deleting non-existent model
    assert not registry.delete_model(999999)

def test_validate_task_compatibility(registry, dummy_model_path):
    """Test task compatibility validation."""
    model_id = registry.register_model(
        name="compat_test",
        format=ModelFormat.onnx,
        task=TaskType.classification,
        domain=Domain.plant_disease,
        weights_path=dummy_model_path
    )
    
    # Test compatible task
    assert registry.validate_task_compatibility(model_id, TaskType.classification)
    
    # Test incompatible task
    assert not registry.validate_task_compatibility(model_id, TaskType.detection)
    
    # Test non-existent model
    assert not registry.validate_task_compatibility(999999, TaskType.classification)

def test_register_model_missing_weights(registry, tmp_path):
    """Test registering model with non-existent weights file."""
    missing_path = tmp_path / "missing.onnx"
    
    with pytest.raises(FileNotFoundError):
        registry.register_model(
            name="missing_weights",
            format=ModelFormat.onnx,
            task=TaskType.classification,
            domain=Domain.plant_disease,
            weights_path=missing_path
        )