import os
from pathlib import Path

def test_config_dirs_exist():
    from core.config import ROOT, DATA, CACHE, SAMPLES, REPORTS, WEIGHTS, DB_PATH
    # All configured paths should exist after import
    for p in (ROOT, DATA, CACHE, SAMPLES, REPORTS, WEIGHTS):
        assert isinstance(p, Path)
        assert p.exists() and p.is_dir()
    assert isinstance(DB_PATH, Path)
