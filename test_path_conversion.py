"""
Test script to verify Windows -> Docker path conversion.

This script tests that Windows paths are correctly converted to Docker container paths.
"""

import sys
import os
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from agvision.ui.workers.api_worker import convert_path_to_docker, convert_config_paths_to_docker


def test_path_conversion():
    """Test individual path conversions."""
    print("=" * 80)
    print("Testing Path Conversion")
    print("=" * 80)
    
    test_cases = [
        # (input_path, expected_output)
        (r"C:\AgDetection\agvision\data\benchmarks\segmentation\deep-weeds-segmentation\train\images",
         "/app/agvision/data/benchmarks/segmentation/deep-weeds-segmentation/train/images"),
        
        (r"C:\AgDetection\agvision\data\benchmarks\segmentation\deep-weeds-segmentation\masks\train",
         "/app/agvision/data/benchmarks/segmentation/deep-weeds-segmentation/masks/train"),
        
        (r"C:\AgDetection\agvision\data\models\model.pt",
         "/app/agvision/data/models/model.pt"),
        
        ("train\\images",
         "train/images"),  # Relative paths should just normalize slashes
    ]
    
    all_passed = True
    for i, (input_path, expected) in enumerate(test_cases, 1):
        result = convert_path_to_docker(input_path)
        passed = result == expected
        all_passed = all_passed and passed
        
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"\nTest {i}: {status}")
        print(f"  Input:    {input_path}")
        print(f"  Expected: {expected}")
        print(f"  Got:      {result}")
    
    return all_passed


def test_config_conversion():
    """Test config dict conversion."""
    print("\n" + "=" * 80)
    print("Testing Config Dictionary Conversion")
    print("=" * 80)
    
    # Sample config dict similar to what's sent to the server
    config = {
        "task": "segmentation",
        "benchmark_name": "deep_weeds_seg",
        "dataset": {
            "kind": "masks_segmentation",
            "root": r"C:\AgDetection\agvision\data\benchmarks\segmentation\deep-weeds-segmentation",
            "img_dir": "train\\images",
            "mask_dir": "masks\\train",
            "split": "test"
        },
        "model": {
            "format": "pytorch",
            "weights": r"C:\AgDetection\agvision\data\models\segmentation\deep_weeds\model.pt",
            "name": "test_model"
        },
        "paths": {
            "data_root": r"C:\AgDetection\agvision\data",
            "runs_root": r"C:\AgDetection\runs"
        }
    }
    
    print("\nBefore conversion:")
    print(f"  dataset.root: {config['dataset']['root']}")
    print(f"  dataset.img_dir: {config['dataset']['img_dir']}")
    print(f"  model.weights: {config['model']['weights']}")
    print(f"  paths.data_root: {config['paths']['data_root']}")
    
    # Convert
    convert_config_paths_to_docker(config)
    
    print("\nAfter conversion:")
    print(f"  dataset.root: {config['dataset']['root']}")
    print(f"  dataset.img_dir: {config['dataset']['img_dir']}")
    print(f"  model.weights: {config['model']['weights']}")
    print(f"  paths.data_root: {config['paths']['data_root']}")
    
    # Verify no backslashes remain in paths
    all_good = True
    for key, value in config['dataset'].items():
        if isinstance(value, str) and '\\' in value:
            print(f"\n✗ FAIL: Backslash found in dataset.{key}: {value}")
            all_good = False
    
    if '\\' in str(config['model'].get('weights', '')):
        print(f"\n✗ FAIL: Backslash found in model.weights: {config['model']['weights']}")
        all_good = False
    
    if all_good:
        print("\n✓ PASS: All paths properly converted (no backslashes)")
    
    return all_good


def main():
    """Run all tests."""
    print("\n" + "=" * 80)
    print("Windows -> Docker Path Conversion Test Suite")
    print("=" * 80)
    print(f"Platform: {sys.platform}")
    print(f"Current directory: {os.getcwd()}")
    print()
    
    test1_passed = test_path_conversion()
    test2_passed = test_config_conversion()
    
    print("\n" + "=" * 80)
    print("Test Results")
    print("=" * 80)
    print(f"Individual path conversion: {'✓ PASS' if test1_passed else '✗ FAIL'}")
    print(f"Config dict conversion:     {'✓ PASS' if test2_passed else '✗ FAIL'}")
    
    if test1_passed and test2_passed:
        print("\n✓ All tests passed!")
        return 0
    else:
        print("\n✗ Some tests failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())

