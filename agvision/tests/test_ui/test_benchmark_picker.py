"""Tests for the updated BenchmarkPicker component."""
from __future__ import annotations

import json
import pytest
from pathlib import Path

from PyQt6.QtWidgets import QMessageBox

from agvision.core.config.schema import TaskType, Domain
from agvision.core.db.client import DBClient
from agvision.core.registry.benchmarks import BenchmarkStore
from ui.state.app_state import AppState
from ui.components.benchmark_picker import BenchmarkPicker

@pytest.fixture
def db_client():
    """Create a DB clientxxxxxxcted to test database."""
    return DBClient("postgresql://agvision:agvision123@localhost:5432/agvision_test")

@pytest.fixture
def store(db_client):
    """Create a BenchmarkStore instance."""
    return BenchmarkStore(db_client)

@pytest.fixture
def sample_yaml(tmp_path):
    """Create a sample benchmark YAML file."""
    yaml_dir = tmp_path / "configs" / "benchmarks" / "p1"
    yaml_dir.mkdir(parents=True)
    yaml_path = yaml_dir / "benchmark.yaml"
    
    data = {
        "name": "Test Benchmark",
        "task": "classification",
        "dataset": {
            "kind": "classification_folder",
            "root": "data/test",
            "train_dir": "train"
        }
    }
    
    yaml_path.write_text(json.dumps(data))
    return yaml_path

def test_benchmark_picker_initial_state(qtbot, monkeypatch):
    """Test initial state of BenchmarkPicker."""
    state = AppState(domain="P1")
    picker = BenchmarkPicker(state)
    qtbot.addWidget(picker)
    
    assert state.benchmark_id is None
    assert state.benchmark_summary == {}
    assert picker.cmb_benchmarks.count() > 0  # At least placeholder item
    assert picker.txt_summary.toPlainText() == ""

def test_benchmark_selection(qtbot, store, monkeypatch):
    """Test selecting a benchmark from dropdown."""
    # Create test benchmark in DB
    benchmark_id = store.create_benchmark(
        name="Test Bench",
        task=TaskType.classification,
        domain=Domain.plant_disease,
        dataset_config={
            "kind": "classification_folder",
            "root": "data/test"
        }
    )
    
    state = AppState(domain="P1")
    picker = BenchmarkPicker(state)
    qtbot.addWidget(picker)
    
    # Select benchmark from dropdown
    index = picker.cmb_benchmarks.findData(benchmark_id)
    assert index > 0
    picker.cmb_benchmarks.setCurrentIndex(index)
    
    # Verify state updates
    assert state.benchmark_id == benchmark_id
    assert state.benchmark_summary["name"] == "Test Bench"
    assert "Test Bench" in picker.txt_summary.toPlainText()

def test_domain_change(qtbot, store, monkeypatch):
    """Test behavior when domain changes."""
    state = AppState(domain="P1")
    picker = BenchmarkPicker(state)
    qtbot.addWidget(picker)
    
    # Change domain
    state.domain = "P2"
    picker.on_domain_changed()
    
    # Verify state cleared
    assert state.benchmark_id is None
    assert state.benchmark_summary == {}
    assert picker.txt_summary.toPlainText() == ""

def test_yaml_import(qtbot, store, monkeypatch, tmp_path):
    """Test importing benchmarks from YAML."""
    # Create test YAML files
    bench_dir = tmp_path / "configs" / "benchmarks" / "p1"
    bench_dir.mkdir(parents=True)
    
    for i in range(3):
        yaml_path = bench_dir / f"bench{i}.yaml"
        data = {
            "name": f"Benchmark {i}",
            "task": "classification",
            "dataset": {
                "kind": "classification_folder",
                "root": f"data/test{i}"
            }
        }
        yaml_path.write_text(json.dumps(data))
    
    # Mock config directory path
    monkeypatch.setattr(Path, "exists", lambda _: True)
    monkeypatch.setattr(Path, "rglob", lambda _, pattern: bench_dir.rglob(pattern))
    
    state = AppState(domain="P1")
    picker = BenchmarkPicker(state)
    qtbot.addWidget(picker)
    
    # Import YAML files
    picker._import_yaml()
    
    # Verify benchmarks were imported
    assert "Successfully imported" in picker.txt_summary.toPlainText()
    assert picker.cmb_benchmarks.count() > 3  # Placeholder + imported items

def test_error_handling(qtbot, monkeypatch):
    """Test error handling in UI."""
    def mock_list_benchmarks(*args, **kwargs):
        raise Exception("DB Error")
    
    state = AppState(domain="P1")
    picker = BenchmarkPicker(state)
    qtbot.addWidget(picker)
    
    # Mock store method to raise error
    monkeypatch.setattr(BenchmarkStore, "list_benchmarks", mock_list_benchmarks)
    
    # Trigger update
    picker._update_benchmark_list()
    
    # Verify error shown
    assert "Error" in picker.txt_summary.toPlainText()
