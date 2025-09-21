# Verify pairing for masks_segmentation datasets
from pathlib import Path

ROOT = Path(r"data/benchmarks/segmentation/coco8-seg-masks")  # עדכני אם צריך
IMAGES = ROOT / "images"
MASKS  = ROOT / "masks"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

ok = 0
missing = []

for img in IMAGES.rglob("*"):
    if not img.is_file() or img.suffix.lower() not in IMG_EXTS:
        continue
    rel = img.relative_to(IMAGES).with_suffix(".png")  # same subpath, .png mask
    mask = MASKS / rel
    if mask.exists():
        ok += 1
    else:
        missing.append((img, mask))

print(f"Paired: {ok} | Missing pairs: {len(missing)}")
for img, mask in missing[:20]:
    print(f"- No mask for: {img}  (expected: {mask})")
