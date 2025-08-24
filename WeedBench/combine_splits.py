from pathlib import Path
import pandas as pd
from loguru import logger
import shutil

ROOT = Path(r"C:/Users/r0586/OneDrive/שולחן העבודה/archive/labels")
DST  = Path(r"C:/datasets/weed")
DST.mkdir(parents=True, exist_ok=True)

for split in ("train", "val", "test"):
    parts = sorted(ROOT.glob(f"{split}_subset*.csv"))
    if not parts:
        logger.warning(f"No subset CSVs found for '{split}' under {ROOT}")
        continue
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    out = DST / f"{split}.csv"
    df.to_csv(out, index=False)
    logger.success(f"Wrote {out} ({len(df)} rows)")

# copy class-labels mapping if exists
src_labels = ROOT / "labels.csv"
if src_labels.exists():
    shutil.copy2(src_labels, DST / "labels.csv")
    logger.info(f"Copied labels.csv → {DST / 'labels.csv'}")

logger.info("Done.")
