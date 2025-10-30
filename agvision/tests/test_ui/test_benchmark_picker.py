# -*- coding: utf-8 -*-
# Verify loading a benchmark ID updates AppState and clears on domain change.

import sys
import yaml
from pathlib import Path
import pytest

repo_root = Path(__file__).resolve().parents[2]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from agvision.ui.state.app_state import AppState
from agvision.ui.components.benchmark_picker import BenchmarkPicker

@pytest.fixture
def benchmark_yaml(tmp_path):
    """Create a temporary benchmark YAML file."""
    yaml_dir = tmp_path / "configs" / "benchmarks" / "p1"
    yaml_dir.mkdir(parents=True)
    yaml_path = yaml_dir / "bench-123.yaml"
    
    data = {
        "name": "Test Benchmark",
        "task": "detection",
        "dataset": {
            "img_dir": "data/images",
            "ann_file": "data/annotations.json"
        }
    }
    
    yaml_path.write_text(yaml.dump(data))
    return yaml_path

def test_benchmark_picker_load_and_domain_reset(qtbot, benchmark_yaml, monkeypatch):
    # Mock the configs directory to point to our temp directory
    monkeypatch.chdir(benchmark_yaml.parents[3])
    
    state = AppState(domain="P1")
    w = BenchmarkPicker(state)
    qtbot.addWidget(w)

    w.ed_id.setText("bench-123")
    w._load()
    assert state.benchmark_id == "bench-123"
    assert "name" in state.benchmark_summary

    # Simulate domain tab change
    w.on_domain_changed()
    assert state.benchmark_id is None
    assert state.benchmark_summary == {}
