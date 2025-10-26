# --- Class Mapping Tests ---
"""
These tests cover class mapping functionality in the detector runner.
They test both file-based and inline mapping configurations.
"""
import json
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch
from agvision.core.runners.detector_runner import _normalize_class_map, _make_class_maps, _read_mapping_file

def test_normalize_class_map_empty():
    """Test _normalize_class_map with empty/None inputs."""
    # Arrange
    cfg_empty = MagicMock()
    cfg_empty.dataset.class_map = None
    
    cfg_empty_dict = MagicMock()
    cfg_empty_dict.dataset.class_map = {}
    
    cfg_empty_list = MagicMock()
    cfg_empty_list.dataset.class_map = []
    
    # Act & Assert
    assert _normalize_class_map(cfg_empty) == {}, "Should return empty dict for None"
    assert _normalize_class_map(cfg_empty_dict) == {}, "Should return empty dict for {}"
    assert _normalize_class_map(cfg_empty_list) == {}, "Should return empty dict for []"

def test_normalize_class_map_dict():
    """Test _normalize_class_map with dictionary input."""
    # Arrange
    cfg = MagicMock()
    cfg.dataset.class_map = {"1": "10", 2: 20}
    
    # Act
    result = _normalize_class_map(cfg)
    
    # Assert
    assert result == {1: 10, 2: 20}, "Should convert string keys/values to ints"

def test_normalize_class_map_list():
    """Test _normalize_class_map with list input."""
    # Arrange
    cfg = MagicMock()
    cfg.dataset.class_map = ["10", 20, "30"]
    
    # Act
    result = _normalize_class_map(cfg)
    
    # Assert
    assert result == {0: 10, 1: 20, 2: 30}, "Should use indices as keys and convert to ints"

def test_normalize_class_map_inline_json():
    """Test _normalize_class_map with inline JSON string."""
    # Arrange
    cfg = MagicMock()
    # Test both dict and list formats
    configs = [
        ("""{"1": 10, "2": 20}""", {1: 10, 2: 20}),
        ("""[10, 20, 30]""", {0: 10, 1: 20, 2: 30}),
    ]
    
    # Act & Assert
    for input_str, expected in configs:
        cfg.dataset.class_map = input_str
        result = _normalize_class_map(cfg)
        assert result == expected, f"Failed for input: {input_str}"

def test_normalize_class_map_file(tmp_path: Path):
    """Test _normalize_class_map with file path input."""
    # Arrange
    # Create test files
    json_file = tmp_path / "map.json"
    json_file.write_text("""{"1": 10, "2": 20}""")
    
    yaml_file = tmp_path / "map.yaml"
    yaml_file.write_text("""
1: 10
2: 20
""".lstrip())  # Remove leading whitespace to ensure proper YAML format
    
    cfg = MagicMock()
    cfg.dataset.root = str(tmp_path)
    expected = {1: 10, 2: 20}
    
    # Act & Assert - JSON file
    cfg.dataset.class_map = str(json_file)
    result = _normalize_class_map(cfg)
    assert result == expected, "Failed to load JSON file mapping"
    
    # Act & Assert - YAML file
    cfg.dataset.class_map = str(yaml_file)
    result = _normalize_class_map(cfg)
    assert result == expected, "Failed to load YAML file mapping"

def test_normalize_class_map_errors():
    """Test _normalize_class_map error handling."""
    # Arrange
    cfg = MagicMock()

    # Test invalid JSON string
    cfg.dataset.class_map = "{invalid:json}"
    with pytest.raises(ValueError, match="Failed to parse inline class_map"):
        _normalize_class_map(cfg)

    # Test missing file
    cfg.dataset.class_map = str(Path("C:/nonexistent.json"))  # Use absolute path
    with pytest.raises(FileNotFoundError, match="Class map file not found"):
        _normalize_class_map(cfg)

    # Test valid JSON but not a dict/list
    cfg.dataset.class_map = '"just a string"'  # Valid JSON but wrong type
    with pytest.raises(ValueError, match="must be a dict or list"):
        _normalize_class_map(cfg)
    
    # Test JSON list with non-int values
    cfg.dataset.class_map = '["a", "b"]'  # Valid JSON but values can't be converted to int
    with pytest.raises(ValueError, match="values must be convertible to integers"):
        _normalize_class_map(cfg)
        
    # Test dict with non-int keys
    cfg.dataset.class_map = '{"a": 1, "b": 2}'  # Valid JSON but keys can't be converted to int
    with pytest.raises(ValueError, match="must be convertible to integers"):
        _normalize_class_map(cfg)
    
    # Test relative path without root
    cfg = MagicMock()
    cfg.dataset.class_map = "relative/path.json"
    delattr(cfg.dataset, "root")  # Ensure no root attribute
    with pytest.raises(ValueError, match="require cfg.dataset.root to be set"):
        _normalize_class_map(cfg)


def test_make_class_maps():
    """Test _make_class_maps function."""
    # Arrange
    cfg = MagicMock()
    cfg.dataset.class_map = {1: 10, 2: 20, 3: 30}
    
    # Act
    d2m, m2d = _make_class_maps(cfg)
    
    # Assert
    assert d2m == {1: 10, 2: 20, 3: 30}, "Dataset->Model map incorrect"
    assert m2d == {10: 1, 20: 2, 30: 3}, "Model->Dataset map incorrect"

def test_make_class_maps_empty():
    """Test _make_class_maps with empty mapping."""
    # Arrange
    cfg = MagicMock()
    cfg.dataset.class_map = None
    
    # Act
    d2m, m2d = _make_class_maps(cfg)
    
    # Assert
    assert d2m == {}, "Dataset->Model map should be empty"
    assert m2d == {}, "Model->Dataset map should be empty"

def test_make_class_maps_invalid_inputs():
    """Test _make_class_maps with invalid class map values."""
    # Arrange
    cfg = MagicMock()
    cfg.dataset.class_map = {1: "invalid", 2: None}
    
    # Act/Assert
    with pytest.raises(ValueError):
        _make_class_maps(cfg)