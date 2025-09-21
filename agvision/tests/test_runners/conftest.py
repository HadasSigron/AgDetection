# tests/conftest.py
import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

os.environ.setdefault("AGVISION_TEST", "1")
