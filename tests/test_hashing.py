from __future__ import annotations
from pathlib import Path
from core.utils.hashing import sample_key_for

def test_sample_key_for_returns_stable_fields(tmp_path: Path):
    # Arrange
    f = tmp_path / "x.png"
    f.write_bytes(b"abc")
    # Act
    d = sample_key_for(f)
    # Assert
    assert set(d.keys()) >= {"path", "mtime", "size"}
    assert d["path"].endswith("x.png")
    assert d["size"] == 3
