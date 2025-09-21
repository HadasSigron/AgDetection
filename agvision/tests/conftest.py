# tests/conftest.py
"""
Ensure we can `import core.*` when running tests.
We add the package root (agvision/) to sys.path at collection time.
"""
from __future__ import annotations
import sys
from pathlib import Path

# This file lives at agvision/tests/conftest.py → parent is agvision/
PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))
