# tests/convert/test_utils.py
# -*- coding: utf-8 -*-
"""
Unit tests for conversion utils (hashing, atomic write, file lock).
"""

from __future__ import annotations

from pathlib import Path
from agvision.core.convert import utils as utils_mod


def test_compute_file_hash(tmp_path: Path):
    p = tmp_path / "data.bin"
    p.write_bytes(b"hello world")
    hv = utils_mod.compute_file_hash(p)
    assert isinstance(hv, str) and len(hv) == 64


def test_atomic_write_bytes_creates_file(tmp_path: Path):
    p = tmp_path / "out.bin"
    utils_mod.atomic_write_bytes(p, b"12345")
    assert p.exists() and p.read_bytes() == b"12345"


def test_file_lock_lifecycle(tmp_path: Path):
    target = tmp_path / "locktest"
    lock = utils_mod.FileLock(target)
    with lock:
        assert lock.lockfile.exists()
    assert not lock.lockfile.exists()
