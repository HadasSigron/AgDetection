"""Tests for the Run Results Store."""
from __future__ import annotations

import json
import pytest
import psycopg2
import psycopg2.extensions
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict

from agvision.core.config.schema import TaskType, Domain, ModelFormat
from agvision.core.db.client import DBClient
from agvision.core.registry.models import ModelRegistry
from agvision.core.registry.benchmarks import BenchmarkStore
from agvision.core.registry.runs import RunResultsStore, RunStatus

@pytest.fixture(scope="session", autouse=True)
def setup_test_db():
    """Setup test database in Docker PostgreSQL."""
    # Connect to default database to create test database
    # Connect to default database to run DDL commands
    conn = psycopg2.connect(
        host="localhost",
        port=5432,
        dbname="agdetection",
        user="aguser",
        password="agpassword"
    )
    conn.set_isolation_level(psycopg2.extensions.ISOLATION_LEVEL_AUTOCOMMIT)
    cur = conn.cursor()
    # Drop test database if it exists
    cur.execute("DROP DATABASE IF EXISTS agvision_test")
    # Create fresh test database
    cur.execute("CREATE DATABASE agvision_test")
    cur.close()
    conn.close()
    
@pytest.fixture
def db_client():
    """Create a DB client connected to test database."""
    return DBClient(
        host="localhost",
        port=5432,
        dbname="agvision_test",
        user="aguser",
        password="agpassword"
    )

@pytest.fixture
def store(db_client):
    """Create a RunResultsStore instance with test DB."""
    return RunResultsStore(db_client)

@pytest.fixture
def model_registry(db_client):
    """Create a ModelRegistry instance."""
    return ModelRegistry(db_client)

@pytest.fixture
def benchmark_store(db_client):
    """Create a BenchmarkStore instance."""
    return BenchmarkStore(db_client)

@pytest.fixture
def model_id(model_registry, tmp_path):
    """Create a test model."""
    weights = tmp_path / "model.onnx"
    weights.write_bytes(b"DUMMY MODEL")
    return model_registry.register_model(
        name="test_model",
        format=ModelFormat.onnx,
        task=TaskType.classification,
        domain=Domain.plant_disease,
        weights_path=weights
    )

@pytest.fixture
def benchmark_id(benchmark_store):
    """Create a test benchmark."""
    return benchmark_store.create_benchmark(
        name="test_benchmark",
        task=TaskType.classification,
        domain=Domain.plant_disease,
        dataset_config={
            "kind": "classification_folder",
            "root": "data/test"
        }
    )

@pytest.fixture
def run_config():
    """Create a sample run configuration."""
    return {
        "batch_size": 32,
        "device": "cpu",
        "metrics": ["accuracy", "macro_f1"]
    }

def test_create_run(store, model_id, benchmark_id, run_config):
    """Test creating a new run."""
    run_id = store.create_run(model_id, benchmark_id, run_config)
    assert run_id > 0
    
    run = store.get_run(run_id)
    assert run is not None
    assert run["model_id"] == model_id
    assert run["benchmark_id"] == benchmark_id
    assert run["config"] == run_config
    assert run["status"] == RunStatus.PENDING

def test_update_status(store, model_id, benchmark_id, run_config):
    """Test updating run status."""
    run_id = store.create_run(model_id, benchmark_id, run_config)
    
    # Update to running
    store.update_status(run_id, RunStatus.RUNNING)
    run = store.get_run(run_id)
    assert run["status"] == RunStatus.RUNNING
    assert run["started_at"] is not None
    
    # Update to completed
    store.update_status(run_id, RunStatus.COMPLETED)
    run = store.get_run(run_id)
    assert run["status"] == RunStatus.COMPLETED
    assert run["completed_at"] is not None
    
    # Test error message
    store.update_status(run_id, RunStatus.FAILED, "Test error")
    run = store.get_run(run_id)
    assert run["status"] == RunStatus.FAILED
    assert run["error_message"] == "Test error"

def test_save_results(store, model_id, benchmark_id, run_config, tmp_path):
    """Test saving run results."""
    run_id = store.create_run(model_id, benchmark_id, run_config)
    
    # Create test artifacts
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir()
    (artifacts_dir / "predictions.json").write_text("{}")
    
    metrics = {
        "accuracy": 0.95,
        "macro_f1": 0.92
    }
    
    store.save_results(
        run_id,
        metrics=metrics,
        artifacts_path=artifacts_dir,
        runtime_sec=10.5
    )
    
    run = store.get_run(run_id)
    assert run["status"] == RunStatus.COMPLETED
    assert run["metrics"] == metrics
    assert run["artifacts_path"] == artifacts_dir
    assert run["runtime_sec"] == 10.5
    assert run["completed_at"] is not None

def test_list_runs(store, model_id, benchmark_id, run_config):
    """Test listing runs with filters."""
    # Create multiple runs
    run_ids = []
    for _ in range(3):
        run_id = store.create_run(model_id, benchmark_id, run_config)
        run_ids.append(run_id)
        
    # Filter by model
    runs = store.list_runs(model_id=model_id)
    assert len(runs) == 3
    
    # Filter by benchmark
    runs = store.list_runs(benchmark_id=benchmark_id)
    assert len(runs) == 3
    
    # Filter by status
    store.update_status(run_ids[0], RunStatus.COMPLETED)
    runs = store.list_runs(status=RunStatus.COMPLETED)
    assert len(runs) == 1
    assert runs[0]["id"] == run_ids[0]

def test_get_best_run(store, model_id, benchmark_id, run_config):
    """Test getting best run by metric."""
    # Create runs with different metrics
    metrics_list = [
        {"accuracy": 0.90, "macro_f1": 0.85},
        {"accuracy": 0.95, "macro_f1": 0.92},  # Best accuracy
        {"accuracy": 0.92, "macro_f1": 0.94},  # Best macro_f1
    ]
    
    run_ids = []
    for metrics in metrics_list:
        run_id = store.create_run(model_id, benchmark_id, run_config)
        store.save_results(run_id, metrics=metrics)
        run_ids.append(run_id)
    
    # Test higher_is_better=True
    best = store.get_best_run(model_id, benchmark_id, "accuracy", higher_is_better=True)
    assert best["metrics"]["accuracy"] == 0.95
    
    # Test higher_is_better=False
    best = store.get_best_run(model_id, benchmark_id, "accuracy", higher_is_better=False)
    assert best["metrics"]["accuracy"] == 0.90

def test_compare_runs(store, model_id, benchmark_id, run_config):
    """Test comparing multiple runs."""
    # Create runs with different metrics
    metrics_list = [
        {"accuracy": 0.90, "macro_f1": 0.85},
        {"accuracy": 0.95, "macro_f1": 0.92},
    ]
    
    run_ids = []
    for metrics in metrics_list:
        run_id = store.create_run(model_id, benchmark_id, run_config)
        store.save_results(run_id, metrics=metrics)
        run_ids.append(run_id)
    
    comparison = store.compare_runs(run_ids)
    
    assert len(comparison["runs"]) == 2
    assert "accuracy" in comparison["metrics"]
    assert "macro_f1" in comparison["metrics"]
    assert comparison["metrics"]["accuracy"] == [0.90, 0.95]
    assert comparison["metrics"]["macro_f1"] == [0.85, 0.92]

def test_cleanup_artifacts(store, model_id, benchmark_id, run_config, tmp_path):
    """Test artifact cleanup."""
    # Create old and new runs
    old_date = datetime.utcnow() - timedelta(days=40)
    new_date = datetime.utcnow() - timedelta(days=10)
    
    # Create artifacts
    old_dir = tmp_path / "old"
    new_dir = tmp_path / "new"
    old_dir.mkdir()
    new_dir.mkdir()
    
    # Create runs
    run1 = store.create_run(model_id, benchmark_id, run_config)
    store.save_results(run1, metrics={}, artifacts_path=old_dir)
    
    run2 = store.create_run(model_id, benchmark_id, run_config)
    store.save_results(run2, metrics={}, artifacts_path=new_dir)
    
    # Mock dates (would need proper DB manipulation in real test)
    with store.db.transaction() as cur:
        cur.execute("""
            UPDATE runs 
            SET created_at = %s 
            WHERE id = %s
        """, (old_date, run1))
        cur.execute("""
            UPDATE runs 
            SET created_at = %s 
            WHERE id = %s
        """, (new_date, run2))
    
    # Test cleanup
    to_delete = store.cleanup_artifacts(days_to_keep=30, dry_run=True)
    assert len(to_delete) == 1
    assert to_delete[0] == old_dir

def test_invalid_status(store, model_id, benchmark_id, run_config):
    """Test handling invalid status."""
    run_id = store.create_run(model_id, benchmark_id, run_config)
    
    with pytest.raises(ValueError, match="Invalid status"):
        store.update_status(run_id, "invalid_status")