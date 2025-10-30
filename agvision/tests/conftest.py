# tests/conftest.py
"""
Configure pytest for UI testing and ensure core.* imports work.
We add the package root (agvision/) to sys.path and set up headless testing.
"""
from __future__ import annotations
import os
import sys
from pathlib import Path
import pytest

# This file lives at agvision/tests/conftest.py → parent is agvision/
PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

def pytest_configure(config):
    """Set up the test environment before running tests."""
    # Force Qt to use offscreen platform
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    # Set matplotlib backend to non-interactive
    os.environ["MPLBACKEND"] = "Agg"

@pytest.fixture(autouse=True)
def prevent_show(monkeypatch):
    """Prevent any QWidget.show() calls during testing."""
    from PyQt6.QtWidgets import QWidget
    monkeypatch.setattr(QWidget, "show", lambda *args: None)
    monkeypatch.setattr(QWidget, "showMaximized", lambda *args: None)
    monkeypatch.setattr(QWidget, "showFullScreen", lambda *args: None)
    monkeypatch.setattr(QWidget, "showNormal", lambda *args: None)

@pytest.fixture
def app_state():
    """Provide a fresh AppState for each test."""
    from agvision.ui.state.app_state import AppState
    return AppState()

@pytest.fixture
def mock_dialog(monkeypatch):
    """Mock QDialog.exec to return Accepted without showing dialog."""
    from PyQt6.QtWidgets import QDialog
    monkeypatch.setattr(QDialog, "exec", lambda *args: QDialog.DialogCode.Accepted)
