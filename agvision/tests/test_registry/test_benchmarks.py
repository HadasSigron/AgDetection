"""Tests for the Benchmark Store."""
from __future__ import annotations

import yaml
import pytest
from pathlib import Path

from agvision.core.config.schema import TaskType, Domain, DatasetConfig
from agvision.core.db.client import DBClient
from agvision.core.registry.benchmarks import BenchmarkStore

@pytest.fixture
def db_client():
    """Create a DB client connected to test database."""
    return DBClient("postgresql://agvision:agvision123@localhost:5432/agvision_test")

@pytest.fixture
def store(db_client):
    """Create a BenchmarkStore instance with test DB."""
    return BenchmarkStore(db_client)

@pytest.fixture
def sample_yaml(tmp_path):
    """Create a sample benchmark YAML file."""
    yaml_path = tmp_path / "benchmark.yaml"
    data = {
        "name": "Test Benchmark",
        "task": "classification",
        "domain": "plant_disease",
        "dataset": {
            "kind": "classification_folder",
            "root": "data/benchmarks/test",
            "train_dir": "train",
            "val_dir": "val",
            "extensions": [".jpg", ".jpeg", ".png"]
        },
        "eval": {
            "batch_size": 32,
            "metrics": ["accuracy", "macro_f1"]
        }
    }
    
    yaml_path.write_text(yaml.dump(data))
    return yaml_path

def test_create_benchmark(store):
    """Test creating a benchmark with direct parameters."""
    dataset_config = {
        "kind": "classification_folder",
        "root": "data/test",
        "train_dir": "train",
        "val_dir": "val"
    }
    
    benchmark_id = store.create_benchmark(
        name="test_benchmark",
        task=TaskType.classification,
        domain=Domain.plant_disease,
        dataset_config=dataset_config,
        eval_config={"batch_size": 32}
    )
    
    assert benchmark_id > 0
    
    # Verify we can retrieve it
    benchmark = store.get_benchmark(benchmark_id)
    assert benchmark is not None
    assert benchmark["name"] == "test_benchmark"
    assert benchmark["task"] == TaskType.classification.value
    assert benchmark["domain"] == Domain.plant_disease.value
    assert benchmark["dataset_config"] == dataset_config
    assert benchmark["eval_config"]["batch_size"] == 32

def test_list_benchmarks(store):
    """Test listing benchmarks with filters."""
    # Add test benchmarks
    dataset_config = {"kind": "classification_folder", "root": "data/test"}
    
    store.create_benchmark(
        name="bench1",
        task=TaskType.classification,
        domain=Domain.plant_disease,
        dataset_config=dataset_config
    )
    
    store.create_benchmark(
        name="bench2",
        task=TaskType.detection,
        domain=Domain.plant_disease,
        dataset_config={"kind": "coco_detection", "root": "data/test"}
    )
    
    # Test filtering by task
    benchmarks = store.list_benchmarks(task=TaskType.classification)
    assert len(benchmarks) == 1
    assert benchmarks[0]["name"] == "bench1"
    
    # Test filtering by domain
    benchmarks = store.list_benchmarks(domain=Domain.plant_disease)
    assert len(benchmarks) == 2

def test_import_from_yaml(store, sample_yaml):
    """Test importing benchmark from YAML file."""
    benchmark_id = store.import_from_yaml(sample_yaml)
    
    benchmark = store.get_benchmark(benchmark_id)
    assert benchmark is not None
    assert benchmark["name"] == "Test Benchmark"
    assert benchmark["task"] == TaskType.classification.value
    assert benchmark["domain"] == Domain.plant_disease.value
    assert benchmark["dataset_config"]["kind"] == "classification_folder"
    assert benchmark["eval_config"]["batch_size"] == 32

def test_export_to_yaml(store, tmp_path):
    """Test exporting benchmark to YAML file."""
    # Create benchmark
    dataset_config = {
        "kind": "classification_folder",
        "root": "data/test",
        "train_dir": "train"
    }
    
    benchmark_id = store.create_benchmark(
        name="export_test",
        task=TaskType.classification,
        domain=Domain.plant_disease,
        dataset_config=dataset_config,
        eval_config={"batch_size": 32}
    )
    
    # Export to YAML
    yaml_path = tmp_path / "export.yaml"
    store.export_to_yaml(benchmark_id, yaml_path)
    
    # Verify YAML content
    data = yaml.safe_load(yaml_path.read_text())
    assert data["name"] == "export_test"
    assert data["task"] == TaskType.classification.value
    assert data["domain"] == Domain.plant_disease.value
    assert data["dataset"] == dataset_config
    assert data["eval"]["batch_size"] == 32

def test_migrate_yaml_directory(store, tmp_path):
    """Test migrating multiple YAML files."""
    # Create test YAML files
    yaml_dir = tmp_path / "benchmarks"
    yaml_dir.mkdir()
    
    for i in range(3):
        yaml_path = yaml_dir / f"bench{i}.yaml"
        data = {
            "name": f"Benchmark {i}",
            "task": "classification",
            "dataset": {
                "kind": "classification_folder",
                "root": f"data/test{i}"
            }
        }
        yaml_path.write_text(yaml.dump(data))
    
    # Migrate directory
    benchmark_ids = store.migrate_yaml_directory(yaml_dir)
    assert len(benchmark_ids) == 3
    
    # Verify all benchmarks were created
    for i in range(3):
        benchmark = store.get_benchmark(benchmark_ids[i])
        assert benchmark is not None
        assert benchmark["name"] == f"Benchmark {i}"

def test_invalid_yaml_import(store, tmp_path):
    """Test importing invalid YAML files."""
    yaml_path = tmp_path / "invalid.yaml"
    
    # Test missing task
    yaml_path.write_text(yaml.dump({"name": "Invalid", "dataset": {}}))
    with pytest.raises(ValueError, match="YAML must specify 'task'"):
        store.import_from_yaml(yaml_path)
    
    # Test missing dataset
    yaml_path.write_text(yaml.dump({"name": "Invalid", "task": "classification"}))
    with pytest.raises(ValueError, match="YAML must contain 'dataset' configuration"):
        store.import_from_yaml(yaml_path)
    
    # Test invalid task type
    yaml_path.write_text(yaml.dump({
        "name": "Invalid",
        "task": "invalid_task",
        "dataset": {"kind": "classification_folder"}
    }))
    with pytest.raises(ValueError, match="Invalid task type"):
        store.import_from_yaml(yaml_path)

def test_import_non_existent_yaml(store):
    """Test importing non-existent YAML file."""
    with pytest.raises(FileNotFoundError):
        store.import_from_yaml("non_existent.yaml")