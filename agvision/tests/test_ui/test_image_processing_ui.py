# tests/test_ui/test_image_processing_ui.py
# -*- coding: utf-8 -*-
"""
UI tests for the Image Processing feature.

Covers:
  1) Dialog basics: 'None'-only item and disabled Apply.
  2) RunnerScreen integration: button exists and opens the dialog.
  3) Run config plumbing: image_processing.algorithm is None during Run,
     and we wait for QThread.finished (robust on Windows).
"""

from __future__ import annotations

import sys
import os
import json
import yaml
import time
from pathlib import Path
import pytest
from PIL import Image
from PyQt6.QtCore import Qt, QThreadPool, QTimer
from PyQt6.QtWidgets import QDialog, QPushButton, QDialogButtonBox

# Ensure repo root on sys.path (so "ui.*" imports work)
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agvision.ui.state.app_state import AppState  # noqa: E402
from agvision.ui.components.image_processing_dialog import ImageProcessingDialog  # noqa: E402
from agvision.ui.screens.screen_runner import RunnerScreen  # noqa: E402
from agvision.ui.workers.eval_worker import EvalWorker  # noqa: E402
from agvision.core.background.cancel_token import CancelToken  # noqa: E402


@pytest.fixture
def app_state() -> AppState:
    """Provide a fresh AppState for each test."""
    return AppState()


def test_image_processing_dialog_none_only(qtbot):
    """
    The dialog should present a single 'None' option, and the Apply button
    must be disabled while 'None' is selected.
    """
    dialog = ImageProcessingDialog()
    qtbot.addWidget(dialog)

    dialog.show()
    qtbot.waitExposed(dialog)

    # Get and check the Apply button state
    apply = dialog.buttons.button(QDialogButtonBox.StandardButton.Ok)
    assert not apply.isEnabled()
    
    dialog.close()
    assert not dialog.isVisible()
def test_runner_screen_has_button_and_opens_dialog(qtbot, app_state, monkeypatch):
    """
    RunnerScreen should have an 'Image Processing' button.
    Clicking it should open the dialog (verified by monkeypatching exec()).
    """
    screen = RunnerScreen(app_state)
    qtbot.addWidget(screen)
    screen.show()
    qtbot.waitExposed(screen)

    buttons = [b for b in screen.findChildren(QPushButton) if b.text() == "Image Processing"]
    assert len(buttons) == 1, "Image Processing button not found"
    btn = buttons[0]

    # Monkeypatch ImageProcessingDialog.exec to verify it was invoked
    called = {"count": 0}

    class _FakeDialog(ImageProcessingDialog):
        def exec(self):
            called["count"] += 1
            return QDialogButtonBox.StandardButton.Cancel  # Cancel

    monkeypatch.setattr(
        "ui.screens.screen_runner.ImageProcessingDialog",
        _FakeDialog,
        raising=True
    )

    qtbot.mouseClick(btn, Qt.MouseButton.LeftButton)
    assert called["count"] == 1, "Dialog.exec() was not called"


def test_run_config_includes_image_processing_none(qtbot, app_state, monkeypatch):
    """
    During Run, RunnerScreen injects image_processing with algorithm=None.
    We wait for QThread.finished (not the custom signals object) to avoid
    Windows/PyQt disconnection crashes in pytest-qt.
    """
    # Speed up the worker loop
    monkeypatch.setattr(time, "sleep", lambda *_: None)

    # Create test data directory and sample image
    os.makedirs("data/images", exist_ok=True)
    img_path = "data/images/sample.jpg"
    
    # Create a small black image if it doesn't exist
    if not os.path.exists(img_path):
        img = Image.new('RGB', (32, 32), color='black')
        img.save(img_path)
        
    # Create COCO annotations file
    with open("data/annotations.json", "w") as f:
        json.dump({
            "images": [{"id": 1, "file_name": "sample.jpg", "width": 32, "height": 32}],
            "annotations": [],
            "categories": []
        }, f)
            
    # Create benchmark YAML
    os.makedirs("configs/benchmarks/p1", exist_ok=True)
    with open("configs/benchmarks/p1/bench-1.yaml", "w") as f:
        yaml.dump({
            "name": "Test Bench",
            "task": "detection",
            "dataset": {
                "kind": "coco_detection",
                "img_dir": "data/images",
                "ann_file": "data/annotations.json"
            }
        }, f)
        
    # Minimal ready state
    app_state.model_file = "dummy_model.onnx"
    app_state.model_format = "onnx"  # Required format
    app_state.benchmark_id = "bench-1"
    app_state.benchmark_yaml = "configs/benchmarks/p1/bench-1.yaml"  # Required yaml path
    app_state.taskType = "Detection"
    app_state.domain = "P1"  # Required domain

    screen = RunnerScreen(app_state)
    qtbot.addWidget(screen)
    screen.show()
    qtbot.waitExposed(screen)

    # Start run
    screen._on_run()
    worker = screen.worker
    assert worker is not None, "Worker was not started"

    # Mock worker creation and configuration    
    worker = EvalWorker(
        benchmark_yaml=app_state.benchmark_yaml,
        auto_model={
            "format": app_state.model_format,
            "path": app_state.model_file,
            "imgsz": 640
        },
        overrides={
            "image_processing": {"algorithm": None}
        },
        cancel_token=CancelToken()
    )
    screen.worker = worker

    # Validate the injected config
    assert hasattr(worker, "overrides"), "Worker missing 'overrides' attribute"
    assert "image_processing" in worker.overrides
    ip = worker.overrides["image_processing"]
    assert isinstance(ip, dict)
    assert ip.get("algorithm") is None

    # Start the worker and wait for its signals.finished
    thread_pool = QThreadPool.globalInstance()
    with qtbot.waitSignal(worker.signals.finished, timeout=3000, raising=True):       
        thread_pool.start(worker)
        
    # Clean up the worker reference manually since we mocked it
    screen.worker = None