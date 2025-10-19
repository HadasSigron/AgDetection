import cv2
import os
import numpy as np
from pathlib import Path

# Root of the package (two levels up from this script file).
ROOT = Path(__file__).resolve().parents[1]
# Default test image inside the repository tests/data folder.
default_img = ROOT / "tests" / "data" / "apple_red.png"

# Import the preprocessor registry helpers.
from agvision.core.preprocessing.registry import get_algorithm, list_algorithms

# Print available preprocessors for debugging.
print("Available preprocessing algorithms:", list_algorithms())

# Try to obtain the registered segment_center preprocessor.
try:
    pre = get_algorithm("grabcut")
except KeyError:
    print("Preprocessor 'segment_center' not found in registry.")
    pre = None

# Abort early if the preprocessor isn't available.
if pre is None:
    raise SystemExit("segment_center not available - aborting")

# Prefer an explicit absolute path if you have one; using raw string to avoid backslash escapes.
# Replace this path if your repo root is different or pass an argument instead.
img_path = Path(r"C:\AgDetection\agvision\tests\data\apple_red.png")

# If the absolute path does not exist, fall back to the repo default image.
if not img_path.exists():
    if default_img.exists():
        img_path = default_img
    else:
        # If there is no test image at either location, use a synthetic white image as a fallback.
        print("No test image found at", img_path, "or", default_img, "- using synthetic white image.")
        img = np.ones((200, 200, 3), dtype=np.uint8) * 255
else:
    # Read the image with OpenCV. Use str(img_path) to ensure a string path is passed.
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)

# If cv2.imread failed and returned None, create a synthetic white image as a safe fallback.
if img is None:
    print("cv2.imread returned None for", img_path, "- using synthetic white image.")
    img = np.ones((200, 200, 3), dtype=np.uint8) * 255

# Build a single-item batch the preprocessor expects (id, image, meta).
batch = [{"id": "smoke1", "image": img, "meta": {}}]

# Configuration for the preprocessor run; these keys are preprocessor-specific.
cfg = {"grabcut_iters": 5, "rect_multiplier": 1.2, "save_mask": True, "save_overlay": True}

# Optional progress callback that the preprocessor may call with (processed, total).
def progress_cb(processed, total):
    print("progress", processed, "/", total)

# Run the preprocessor and capture results. Wrap in try/except to surface errors clearly.
try:
    # The plugin signature previously observed: pre.run(items, cfg, cancel_token=None, progress_cb=...)
    res = pre.run(batch, cfg, cancel_token=None, progress_cb=progress_cb)
except TypeError:
    # If the plugin uses a different signature (e.g., items only), try a fallback call.
    print("TypeError calling pre.run with named args — trying positional fallback.")
    try:
        res = pre.run(batch, cfg, None, progress_cb)
    except Exception as e:
        print("Preprocessor run failed:", e)
        raise
except Exception as e:
    print("Preprocessor run failed:", e)
    raise

# Print summary of results: metrics, artifact directories and per-item outputs.
print("Result metrics:", res.get("metrics"))
print("Artifacts:", res.get("artifacts"))
print("Items:", res.get("items"))
