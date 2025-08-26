from __future__ import annotations
import pytest
from pathlib import Path
from core.datasets.plantdoc_adapter import PlantDocDataset


def test_dataset_loads_images_and_classes(tmp_dataset: Path):
    # Arrange
    root = tmp_dataset

    # Act
    ds = PlantDocDataset(root, transform=PlantDocDataset.default_transforms(224))

    # Assert (Arrange / Act / Assert)
    # We don't assume an exact count because the dataset scans recursively.
    assert len(ds) >= 3, "Dataset should contain at least the three images we created"

    # Class mapping is deterministic (sorted by folder name)
    assert set(ds.class_to_idx.keys()) == {"class_a", "class_b"}

    # All returned labels must belong to the declared class indices
    allowed_labels = set(ds.class_to_idx.values())
    labels_seen = {ds[i][1] for i in range(len(ds))}
    assert labels_seen <= allowed_labels

    # Sanity check on a single sample shape/types/path
    x, y, p = ds[0]
    assert x.ndim == 3 and x.shape[0] == 3, "Tensor must be CHW with 3 channels"
    assert isinstance(y, int)
    assert p.lower().endswith(".png")


def test_make_loader_returns_dataloader(tmp_dataset: Path):
    # Arrange
    root = tmp_dataset

    # Act
    loader = PlantDocDataset.make_loader(root, batch_size=2, num_workers=0, size=224)

    # Assert
    imgs, labels, paths = next(iter(loader))
    assert 1 <= imgs.shape[0] <= 2
    assert len(labels) == imgs.shape[0]
    assert len(paths) == imgs.shape[0]


def test_dataset_errors_on_empty_root(tmp_path: Path):
    # Arrange
    empty_root = tmp_path / "empty"
    empty_root.mkdir()

    # Act / Assert
    with pytest.raises(ValueError):
        PlantDocDataset(empty_root)
