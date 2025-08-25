# ─────────────────────────────
# 🧮 core/utils/hashing.py
# ─────────────────────────────
from pathlib import Path
import os


def sample_key_for(path: Path):
    p = Path(path)
    st = p.stat()
    return dict(path=str(p), mtime=st.st_mtime, size=st.st_size)
