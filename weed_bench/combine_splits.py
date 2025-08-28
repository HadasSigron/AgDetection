from pathlib import Path
import pandas as pd
import shutil
import logging

logger = logging.getLogger(__name__)

def merge_splits(root: Path, dst: Path):
    root = Path(root)
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)

    for split in ("train", "val", "test"):
        parts = sorted(root.glob(f"{split}_subset*.csv"))
        if not parts:
            logger.warning(f"No subset CSVs found for '{split}' under {root}")
            continue
        df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
        out = dst / f"{split}.csv"
        df.to_csv(out, index=False)
        logger.info(f"Wrote {out} ({len(df)} rows)")

    src_labels = root / "labels.csv"
    if src_labels.exists():
        shutil.copy2(src_labels, dst / "labels.csv")
        logger.info(f"Copied labels.csv → {dst / 'labels.csv'}")

if __name__ == "__main__":
    from pathlib import Path
    ROOT = Path(r"...")
    DST = Path(r"...")
    merge_splits(ROOT, DST)
