"""
Sanity checks for ClassificationFolderAdapter:
  - split auto-detection: train/val/test
  - 'test' is unlabeled by design (label=None)
  - train+test only → 'test' is used as eval split (labels remapped)
  - flat layout (classes directly under root) → single 'val' split
  - stable, consecutive sample IDs across splits
"""

from __future__ import annotations
from pathlib import Path
from types import SimpleNamespace as NS

from agvision.core.datasets.classification_folder import ClassificationFolderAdapter


def _mk(p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"\x00")


def test_adapter_builds_and_remaps_labels(tmp_path: Path):
    root = tmp_path / "root"
    # train/val labeled; test considered unlabeled by design
    for split in ("train", "val", "test"):
        for c in ("Corn", "Wheat"):
            _mk(root / split / c / f"{c}_0.jpg")
            _mk(root / split / c / f"{c}_1.jpg")

    cfg = NS(dataset=NS(root=str(root), train_dir=None, val_dir=None, test_dir=None, extensions=[".jpg"]))
    ad = ClassificationFolderAdapter.from_config(cfg)

    assert ad.class_names() == ["Corn", "Wheat"]
    assert ad.num_classes() == 2

    ids = []
    for sp in ("train", "val", "test"):
        if ad.split_exists(sp):
            for s in ad.iter_samples(sp):
                ids.append(int(s["id"]))
                if sp in ("train", "val"):
                    assert s["label"] in (0, 1)   # labeled splits
                else:
                    assert s["label"] is None     # test is unlabeled
    assert ids == sorted(ids)
    assert ids[0] == 1


def test_train_test_only_maps_test_to_val(tmp_path: Path):
    """
    If only train/ and test/ exist (no val/), adapter should treat test/ as eval split.
    Labels must be remapped to 0..K-1 on that eval split.
    """
    root = tmp_path / "root_tt"
    for split in ("train", "test"):
        for c in ("A", "B"):
            _mk(root / split / c / f"{c}_0.jpg")

    cfg = NS(dataset=NS(root=str(root), train_dir=None, val_dir=None, test_dir=None, extensions=[".jpg"]))
    ad = ClassificationFolderAdapter.from_config(cfg)

    assert ad.split_exists("val"), "test/ should be used as eval split when val/ is missing"
    ids = [int(s["id"]) for s in ad.iter_samples("val")]
    labels = [s["label"] for s in ad.iter_samples("val")]
    assert ids == sorted(ids)
    assert set(labels) <= {0, 1}


def test_flat_layout_single_eval_split(tmp_path: Path):
    """
    Flat layout with classes as subfolders directly under root should yield a single 'val' split.
    """
    root = tmp_path / "root_flat"
    for c in ("X", "Y", "Z"):
        _mk(root / c / f"{c}_1.jpg")

    cfg = NS(dataset=NS(root=str(root), train_dir=None, val_dir=None, test_dir=None, extensions=[".jpg"]))
    ad = ClassificationFolderAdapter.from_config(cfg)

    assert ad.split_exists("val")
    assert not ad.split_exists("train")
    assert not ad.split_exists("test")

    ids = [int(s["id"]) for s in ad.iter_samples("val")]
    labels = [s["label"] for s in ad.iter_samples("val")]
    assert ids == sorted(ids)
    assert set(labels) <= {0, 1, 2}
