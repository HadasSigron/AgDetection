
"""
Tests for dataset iteration in detector runner.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
from unittest.mock import MagicMock

from agvision.core.runners.detector_runner import _iter_samples, _image_ids


def test_iter_samples_dict():
    """Test iteration over dataset that returns dict samples."""
    # Arrange
    sample1 = {'id': 1, 'image': np.zeros((10, 10, 3))}
    sample2 = {'id': 2, 'image': np.ones((10, 10, 3))}
    ds = MagicMock()
    ds.__iter__ = lambda _: iter([sample1, sample2])

    # Act
    samples = list(_iter_samples(ds))

    # Assert
    assert len(samples) == 2
    assert samples[0] == sample1
    assert samples[1] == sample2

def test_iter_samples_tuple():
    """Test iteration over dataset that returns (image, meta) tuples."""
    # Arrange
    img1, meta1 = np.zeros((10, 10, 3)), {'id': 1}
    img2, meta2 = np.ones((10, 10, 3)), {'id': 2}
    ds = MagicMock()
    ds.__iter__ = lambda _: iter([(img1, meta1), (img2, meta2)])

    # Act
    samples = list(_iter_samples(ds))

    # Assert
    assert len(samples) == 2
    for sample in samples:
        assert 'image' in sample
        assert isinstance(sample, dict)
    assert samples[0]['id'] == 1
    assert samples[1]['id'] == 2
    assert np.array_equal(samples[0]['image'], img1)
    assert np.array_equal(samples[1]['image'], img2)

def test_iter_samples_custom_iter():
    """Test iteration over dataset with iter_samples method."""
    # Arrange
    sample1 = {'id': 1, 'image': np.zeros((10, 10, 3))}
    sample2 = {'id': 2, 'image': np.ones((10, 10, 3))}
    ds = MagicMock()
    ds.iter_samples = lambda: iter([sample1, sample2])

    # Act
    samples = list(_iter_samples(ds))

    # Assert
    assert len(samples) == 2
    assert samples[0] == sample1
    assert samples[1] == sample2

def test_iter_samples_custom_images():
    """Test iteration over dataset with iter_images method."""
    # Arrange
    sample1 = {'id': 1, 'image': np.zeros((10, 10, 3))}
    sample2 = {'id': 2, 'image': np.ones((10, 10, 3))}
    ds = MagicMock()
    ds.iter_images = lambda: iter([sample1, sample2])

    # Act
    samples = list(_iter_samples(ds))

    # Assert
    assert len(samples) == 2
    assert samples[0] == sample1
    assert samples[1] == sample2

def test_image_ids_with_method():
    """Test _image_ids when dataset has image_ids method."""
    # Arrange
    ds = MagicMock()
    ds.image_ids.return_value = [1, 2, 3]

    # Act
    ids = _image_ids(ds)

    # Assert
    assert ids == [1, 2, 3]
    ds.image_ids.assert_called_once()

def test_image_ids_with_coco():
    """Test _image_ids when dataset has coco_gt."""
    # Arrange
    ds = MagicMock()
    coco = MagicMock()
    coco.getImgIds.return_value = [1, 2, 3]
    ds.coco_gt.return_value = coco

    # Act
    ids = _image_ids(ds)

    # Assert
    assert ids == [1, 2, 3]
    ds.coco_gt.assert_called_once()
    coco.getImgIds.assert_called_once()

def test_image_ids_from_samples():
    """Test _image_ids when dataset only provides samples."""
    # Arrange
    samples = [
        {'id': 1, 'image': np.zeros((10, 10, 3))},
        {'id': 2, 'image': np.ones((10, 10, 3))}
    ]
    ds = MagicMock()
    ds.__iter__ = lambda _: iter(samples)

    # Act
    ids = _image_ids(ds)

    # Assert
    assert ids == [1, 2]