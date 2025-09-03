import importlib.util
from pathlib import Path
import numpy as np
import cv2
import os
import sys
import pytest

def load_module():
    """
    Load scripts/segment_center.py by searching upward from this test file's directory.
    This is robust when pytest's cwd is 'tests' (PyCharm) or project root.
    """
    here = Path(__file__).resolve().parent  # tests/
    # search up to 4 levels for scripts/segment_center.py
    candidate = None
    cur = here
    for _ in range(6):
        p = cur / "scripts" / "segment_center.py"
        if p.exists():
            candidate = p
            break
        if cur.parent == cur:
            break
        cur = cur.parent
    if candidate is None:
        raise FileNotFoundError(
            "Could not find scripts/segment_center.py. "
            f"Searched upward from {here}."
        )
    spec = importlib.util.spec_from_file_location("segment_center", str(candidate))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

# --- Tests start here ---

def test_resize_max_downscales_large_image():
    """Arrange: create large image. Act: call resize_max. Assert: max side <= requested and scale returned."""
    mod = load_module()

    # Arrange
    big = np.zeros((1200, 2000, 3), dtype=np.uint8)  # h=1200, w=2000
    max_size = 800

    # Act
    img_small, scale = mod.resize_max(big, max_size=max_size)

    # Assert
    h2, w2 = img_small.shape[:2]
    assert max(h2, w2) <= max_size, "resize_max should reduce largest side to <= max_size"
    expected_scale = max_size / 2000.0
    assert pytest.approx(scale, rel=1e-3) == expected_scale, "scale should equal max_size / max_dim"

def test_find_best_center_contour_returns_none_on_blank():
    """Arrange: blank image. Act: call find_best_center_contour. Assert: returns None (no contour)."""
    mod = load_module()

    # Arrange
    gray = np.zeros((200, 200), dtype=np.uint8)

    # Act
    c = mod.find_best_center_contour(gray)

    # Assert
    assert c is None, "Blank image should produce no center contour"

def test_find_best_center_contour_detects_center_blob():
    """Arrange: create centered white blob. Act: call find_best_center_contour. Assert: returns contour near center."""
    mod = load_module()

    # Arrange
    gray = np.zeros((201, 201), dtype=np.uint8)
    cv2.circle(gray, (100, 100), 30, 255, -1)  # centered circle

    # Act
    c = mod.find_best_center_contour(gray)

    # Assert
    assert c is not None, "Should detect the centered blob as a contour"
    x, y, w, h = cv2.boundingRect(c)
    assert abs((x + w/2) - 100) < 10 and abs((y + h/2) - 100) < 10

def test_hsv_red_fallback_detects_red_region():
    """Arrange: create BGR image with red circle. Act: call hsv_red_fallback. Assert: mask has positive area at center."""
    mod = load_module()

    # Arrange
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    cv2.circle(img, (100, 100), 30, (0, 0, 255), -1)

    # Act
    mask = mod.hsv_red_fallback(img)

    # Assert
    assert mask.dtype == np.uint8
    assert mask.shape == (200, 200)
    assert mask[100, 100] == 1, "Center of red circle should be marked foreground"
    assert mask.sum() > 0, "Mask should contain some foreground pixels"

def test_auto_grabcut_center_uses_grabcut_when_available(monkeypatch):
    """Arrange: monkeypatch cv2.grabCut to fill mask. Act: call auto_grabcut_center. Assert: mask reflects grabcut output and alpha channel matches."""
    mod = load_module()

    # Arrange
    img = np.full((200, 200, 3), 255, dtype=np.uint8)
    cv2.circle(img, (100, 100), 40, (0, 0, 255), -1)

    def fake_grabcut(img_arg, mask_arg, rect, bgModel, fgModel, iterCount, mode):
        h, w = mask_arg.shape
        yy, xx = np.ogrid[:h, :w]
        circle = (xx - 100) ** 2 + (yy - 100) ** 2 <= 40 ** 2
        mask_arg[:] = 0
        mask_arg[circle] = 1
        return

    monkeypatch.setattr(cv2, "grabCut", fake_grabcut)

    # Act
    mask, rgba, comp = mod.auto_grabcut_center(img, expand_factor=1.2, iterCount=3, max_resize=300)

    # Assert
    assert mask.dtype == np.uint8 and mask.ndim == 2
    assert mask.shape == (200, 200)
    assert mask[100, 100] == 1
    alpha = rgba[:, :, 3]
    assert np.array_equal(alpha, (mask * 255).astype(np.uint8))

def test_auto_grabcut_center_falls_back_to_hsv_when_grabcut_raises(monkeypatch):
    """Arrange: monkeypatch cv2.grabCut to raise. Act: call auto_grabcut_center on red image. Assert: fallback mask (HSV) used."""
    mod = load_module()

    # Arrange
    img = np.zeros((180, 180, 3), dtype=np.uint8)
    cv2.circle(img, (90, 90), 30, (0, 0, 255), -1)

    def raising_grabcut(*args, **kwargs):
        raise RuntimeError("simulated grabcut failure")

    monkeypatch.setattr(cv2, "grabCut", raising_grabcut)

    # Act
    mask, rgba, comp = mod.auto_grabcut_center(img, expand_factor=1.2, iterCount=3, max_resize=300)

    # Assert
    assert mask.sum() > 0, "HSV fallback should mark red region"
    assert np.array_equal(rgba[:, :, 3], (mask * 255).astype(np.uint8))

def test_save_results_writes_files(tmp_path):
    """Arrange: create temp input path + dummy arrays. Act: call save_results. Assert: files exist and sizes are >0."""
    mod = load_module()

    # Arrange
    inp = tmp_path / "input_image.png"
    dummy = np.full((50, 60, 3), 128, dtype=np.uint8)
    cv2.imwrite(str(inp), dummy)

    mask = np.zeros((50, 60), dtype=np.uint8)
    mask[10:30, 15:40] = 1
    alpha = (mask * 255).astype(np.uint8)
    rgba = cv2.merge([dummy[:, :, 0], dummy[:, :, 1], dummy[:, :, 2], alpha])
    comp = dummy.copy()

    # Act
    mask_path, rgba_path, comp_path = mod.save_results(str(inp), mask, rgba, comp, out_prefix=None)

    # Assert
    for p in (mask_path, rgba_path, comp_path):
        assert os.path.exists(p), f"Expected output file {p} to be created"
        assert os.path.getsize(p) > 0

def test_main_calls_save_results_and_exits_gracefully(monkeypatch, capsys):
    """Arrange: monkeypatch cv2.imread and functions to avoid heavy processing. Act: call main with fake argv. Assert: save_results called and printed 'Saved:'."""
    mod = load_module()

    # Arrange
    fake_img = np.full((30, 30, 3), 200, dtype=np.uint8)
    monkeypatch.setattr(cv2, "imread", lambda p, flag: fake_img)

    called = {}

    def fake_auto_grabcut_center(img, *args, **kwargs):
        # Accepts any extra args/kwargs to match real signature calls from main()
        called['auto'] = True
        mask = np.zeros((30, 30), dtype=np.uint8)
        mask[10:20, 10:20] = 1
        rgba = cv2.merge([fake_img[:, :, 0], fake_img[:, :, 1], fake_img[:, :, 2], (mask * 255).astype(np.uint8)])
        comp = fake_img.copy()
        return mask, rgba, comp

    def fake_save_results(input_path, mask, rgba, comp, out_prefix=None):
        called['save'] = True
        return ("a_mask.png", "a_cut.png", "a_on_white.png")

    monkeypatch.setattr(mod, "auto_grabcut_center", fake_auto_grabcut_center)
    monkeypatch.setattr(mod, "save_results", fake_save_results)

    # Act
    mod.main(["prog", "some_input.png"])

    # Assert
    assert called.get('auto', False), "main should call auto_grabcut_center"
    assert called.get('save', False), "main should call save_results"
    captured = capsys.readouterr()
    assert "Saved:" in captured.out
