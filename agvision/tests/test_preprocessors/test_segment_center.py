import pathlib
import sys
import tempfile
import shutil
import os
import importlib
import numpy as np
import pytest
from PIL import Image
import cv2
from unittest.mock import patch

# ensure repo root is on sys.path when running pytest from project root
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agvision.core.preprocessors import registry
import agvision.core.preprocessors.segment_center as sc


@pytest.fixture(autouse=True)
def clear_registry():
    registry._REGISTRY.clear()
    yield
    registry._REGISTRY.clear()


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test outputs"""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.fixture
def sample_image():
    """Create a simple test image with a central object"""
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    # Create a white rectangle in the center
    img[30:70, 30:70] = [255, 255, 255]
    return img


@pytest.fixture
def sample_mask():
    """Create a simple test mask"""
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[30:70, 30:70] = 1
    return mask


@pytest.fixture
def make_batch():
    """Helper to create test batches"""
    def _make_batch(n=2, img_shape=(64, 64, 3)):
        return [
            {"id": str(i), "image": np.random.randint(0, 256, img_shape, dtype=np.uint8), "meta": {}}
            for i in range(n)
        ]
    return _make_batch


class TestHelperFunctions:
    """Test key helper functions"""
    
    def test_ensure_folder(self, temp_dir):
        """Test ensure_folder creates directories"""
        folder_path = os.path.join(temp_dir, "test", "nested", "folder")
        sc.ensure_folder(folder_path)
        assert os.path.exists(folder_path)
        assert os.path.isdir(folder_path)

    def test_save_mask_png(self, temp_dir, sample_mask):
        """Test save_mask_png saves mask correctly"""
        output_path = os.path.join(temp_dir, "test_mask.png")
        sc.save_mask_png(sample_mask, output_path)
        assert os.path.exists(output_path)
        
        # Load and verify
        loaded = np.array(Image.open(output_path))
        assert loaded.shape == sample_mask.shape
        assert loaded.max() == 255

    def test_make_overlay(self, sample_image, sample_mask):
        """Test make_overlay creates proper overlay"""
        overlay = sc.make_overlay(sample_image, sample_mask, alpha=0.5)
        assert isinstance(overlay, Image.Image)
        assert overlay.mode == "RGB"
        assert overlay.size == (sample_image.shape[1], sample_image.shape[0])
        
        # Test with grayscale image
        gray_img = sample_image[:, :, 0]
        overlay_gray = sc.make_overlay(gray_img, sample_mask)
        assert isinstance(overlay_gray, Image.Image)

    def test_extract_object_from_mask(self, sample_image, sample_mask):
        """Test extract_object_from_mask extracts object correctly"""
        extracted = sc.extract_object_from_mask(sample_image, sample_mask)
        
        assert extracted.shape == sample_image.shape
        assert extracted.dtype == np.uint8
        
        # Check that background is white (default)
        background_pixels = extracted[sample_mask == 0]
        assert np.all(background_pixels == [255, 255, 255])
        
        # Check that object pixels are preserved
        object_pixels = extracted[sample_mask == 1]
        original_pixels = sample_image[sample_mask == 1]
        assert np.array_equal(object_pixels, original_pixels)


class TestInternalFunctions:
    """Test key internal functions"""
    
    def test_validate_grabcut_rect(self):
        """Test _validate_grabcut_rect validation logic"""
        img_shape = (200, 200, 3)
        
        # Valid rectangle
        valid_rect = (50, 50, 100, 100)
        assert sc._validate_grabcut_rect(valid_rect, img_shape) == True
        
        # Rectangle outside bounds
        out_of_bounds = (150, 150, 100, 100)
        assert sc._validate_grabcut_rect(out_of_bounds, img_shape) == False
        
        # Rectangle too small
        too_small = (50, 50, 30, 30)
        assert sc._validate_grabcut_rect(too_small, img_shape) == False


class TestGrabCutFunction:
    """Test the main grabcut_extract_mask function"""
    
    def test_grabcut_extract_mask_basic(self, sample_image):
        """Test basic functionality of grabcut_extract_mask"""
        mask = sc.grabcut_extract_mask(sample_image)
        
        assert mask.shape == sample_image.shape[:2]
        assert mask.dtype == np.uint8
        assert np.all((mask == 0) | (mask == 1))
        
    @patch('cv2.grabCut')
    def test_grabcut_exception_fallback(self, mock_grabcut, sample_image):
        """Test that grabcut falls back to Otsu when cv2.grabCut fails"""
        mock_grabcut.side_effect = cv2.error("Mock grabCut error")
        
        mask = sc.grabcut_extract_mask(sample_image)
        
        assert mask.shape == sample_image.shape[:2]
        assert mask.dtype == np.uint8
        mock_grabcut.assert_called_once()


class TestGrabCutAlgorithm:
    """Test the GrabCutAlgorithm class"""
    
    def test_algorithm_registration(self):
        """Test that algorithm registers itself on import"""
        importlib.reload(sc)
        alg = registry.get_algorithm("grabcut")
        assert alg.name == "grabcut"
        assert alg.version == "0.3"
        assert "GrabCut" in alg.description
        
    def test_config_schema(self):
        """Test config schema definition"""
        alg = sc.GrabCutAlgorithm()
        schema = alg.config_schema()
        
        assert isinstance(schema, dict)
        assert schema["type"] == "object"
        assert "properties" in schema
            
    def test_algorithm_run_basic(self, make_batch, temp_dir):
        """Test basic algorithm run"""
        alg = sc.GrabCutAlgorithm()
        batch = make_batch(2)
        config = {"output_root": temp_dir}
        
        result = alg.run(batch, config, cancel_token=lambda: False)
        
        assert result["status"] == "ok"
        assert result["metrics"]["processed_count"] == 2
        assert len(result["items"]) == 2
        assert result["errors"] == []
        
    def test_algorithm_run_with_pil_images(self, temp_dir):
        """Test algorithm with PIL Image inputs"""
        alg = sc.GrabCutAlgorithm()
        
        # Create batch with PIL Images
        pil_img = Image.fromarray(np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8))
        batch = [{"id": "test", "image": pil_img, "meta": {}}]
        config = {"output_root": temp_dir}
        
        result = alg.run(batch, config, cancel_token=lambda: False)
        
        assert result["status"] == "ok"
        assert result["metrics"]["processed_count"] == 1
        
    def test_algorithm_run_cancellation(self, make_batch, temp_dir):
        """Test algorithm cancellation"""
        alg = sc.GrabCutAlgorithm()
        batch = make_batch(3)
        config = {"output_root": temp_dir}
        
        # Cancel after first item
        call_count = 0
        def cancel_token():
            nonlocal call_count
            call_count += 1
            return call_count > 1
            
        result = alg.run(batch, config, cancel_token=cancel_token)
        
        assert result["status"] == "partial"
        assert result["metrics"]["processed_count"] < 3
        
    def test_algorithm_run_with_exceptions(self, temp_dir):
        """Test algorithm handles exceptions gracefully"""
        alg = sc.GrabCutAlgorithm()
        
        # Create batch with invalid image data
        batch = [
            {"id": "valid", "image": np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8), "meta": {}},
            {"id": "invalid", "image": "not an image", "meta": {}}
        ]
        config = {"output_root": temp_dir}
        
        result = alg.run(batch, config, cancel_token=lambda: False)
        
        assert result["status"] == "partial"
        assert result["metrics"]["processed_count"] == 1
        assert len(result["errors"]) == 1
        assert result["errors"][0]["code"] == "PROCESS_ERROR"


class TestEdgeCases:
    """Test key edge cases"""
    
    def test_empty_batch(self, temp_dir):
        """Test algorithm with empty batch"""
        alg = sc.GrabCutAlgorithm()
        batch = []
        config = {"output_root": temp_dir}
        
        result = alg.run(batch, config, cancel_token=lambda: False)
        
        assert result["status"] == "ok"
        assert result["metrics"]["processed_count"] == 0
        assert len(result["items"]) == 0
        
    def test_small_images(self):
        """Test with small images"""
        small_img = np.random.randint(0, 256, (30, 30, 3), dtype=np.uint8)
        mask = sc.grabcut_extract_mask(small_img)
        assert mask.shape == (30, 30)


def test_module_interface():
    """Test that module exports the expected interface"""
    assert hasattr(sc, 'GrabCutAlgorithm')
    assert hasattr(sc, 'grabcut_extract_mask')
    assert hasattr(sc, 'make_overlay')
    assert hasattr(sc, 'extract_object_from_mask')
