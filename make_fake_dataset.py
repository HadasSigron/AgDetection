from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

root = Path("data/samples")
(healthy := root / "healthy").mkdir(parents=True, exist_ok=True)
(diseased := root / "diseased").mkdir(parents=True, exist_ok=True)

def make(img_path, text, color):
    img = Image.new("RGB", (256, 256), color)
    d = ImageDraw.Draw(img)
    d.text((10, 10), text, fill=(255, 255, 255))
    img.save(img_path, "JPEG")

for i in range(10):
    make(healthy / f"h_{i}.jpg", "healthy", (0, 140, 60))
    make(diseased / f"d_{i}.jpg", "diseased", (140, 0, 40))

print("OK: created samples under data/samples/healthy and data/samples/diseased")
