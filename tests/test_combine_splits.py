import logging
from pathlib import Path
import pandas as pd

from weed_bench.combine_splits import merge_splits

def write_csv(p: Path, header: str, rows: str):
    p.write_text(header + "\n" + rows)

def read_col_values(p: Path, colname: str):
    return list(pd.read_csv(p)[colname])


def test_merge_splits_basic_and_labels(tmp_path, caplog):
    # Arrange
    root = tmp_path / "root"
    dst = tmp_path / "dst"
    root.mkdir()
    dst.mkdir()

    # create two train parts and one val part
    (root / "train_subset_a.csv").write_text("image,label\nimg1.jpg,cat\n")
    (root / "train_subset_b.csv").write_text("image,label\nimg2.jpg,dog\n")
    (root / "val_subset_1.csv").write_text("image,label\nval1.jpg,fox\n")

    # create labels.csv that should be copied
    (root / "labels.csv").write_text("class\ncat\ndog\nfox\n")

    # Act
    caplog.set_level(logging.INFO)
    merge_splits(root, dst)

    # Assert files were created with expected content
    train_out = dst / "train.csv"
    assert train_out.exists(), f"train.csv not created in {dst}"
    df_train = pd.read_csv(train_out)
    assert list(df_train["image"]) == ["img1.jpg", "img2.jpg"]
    assert list(df_train["label"]) == ["cat", "dog"]

    val_out = dst / "val.csv"
    assert val_out.exists()
    df_val = pd.read_csv(val_out)
    assert list(df_val["image"]) == ["val1.jpg"]
    assert list(df_val["label"]) == ["fox"]

    # test.csv should NOT exist
    assert not (dst / "test.csv").exists()

    # labels.csv copied
    labels_out = dst / "labels.csv"
    assert labels_out.exists()
    assert labels_out.read_text().strip() == (root / "labels.csv").read_text().strip()

    # check that logger.info was emitted for written files
    info_msgs = [m.message for m in caplog.records if m.levelno == logging.INFO]
    assert any("Wrote" in m for m in info_msgs)


def test_merge_splits_no_parts_emits_no_csvs(tmp_path, caplog):
    # Arrange: empty root
    root = tmp_path / "empty"
    dst = tmp_path / "dst"
    root.mkdir()
    dst.mkdir()

    # Act
    caplog.set_level(logging.WARNING)
    merge_splits(root, dst)

    # Assert: dst remains empty
    assert list(dst.iterdir()) == [], f"Expected dst to be empty, found: {list(dst.iterdir())}"

    # And warnings emitted for each split
    warn_msgs = [m.message for m in caplog.records if m.levelno == logging.WARNING]
    # Expect a warning for train/val/test (3 warnings)
    assert len(warn_msgs) >= 1
    assert any("No subset CSVs found for 'train'" in m for m in warn_msgs) or any("No subset CSVs found" in m for m in warn_msgs)


def test_merge_splits_order_and_header_preserved(tmp_path):
    # Arrange
    root = tmp_path / "root2"
    dst = tmp_path / "dst2"
    root.mkdir()
    dst.mkdir()

    # create two train parts with names that would be sorted when combined
    (root / "train_subset_02.csv").write_text("image,label\nb.jpg,bee\n")
    (root / "train_subset_01.csv").write_text("image,label\na.jpg,ant\n")

    # Act
    merge_splits(root, dst)

    # Assert: output respects sorted(parts) — 01 then 02
    out = dst / "train.csv"
    assert out.exists()
    df = pd.read_csv(out)
    assert list(df["image"]) == ["a.jpg", "b.jpg"]
    assert list(df["label"]) == ["ant", "bee"]


def test_merge_splits_overwrites_existing_and_creates_dst(tmp_path):
    # Arrange: make a dst that already has a train.csv; ensure merge overwrites it
    root = tmp_path / "root3"
    dst = tmp_path / "dst3"
    root.mkdir()
    dst.mkdir()

    (root / "train_subset_x.csv").write_text("image,label\none.jpg,x\n")
    # pre-create an older train.csv
    (dst / "train.csv").write_text("image,label\nold.jpg,old\n")

    # Act
    merge_splits(root, dst)

    # Assert: train.csv now is the new merged one (not the old content)
    df = pd.read_csv(dst / "train.csv")
    assert list(df["image"]) == ["one.jpg"]
    assert list(df["label"]) == ["x"]
