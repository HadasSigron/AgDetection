# core/eval/hashing.py
from __future__ import annotations
from pathlib import Path
from typing import Any, Mapping
import hashlib, json, os

__all__ = [
    "sha256_file", "normalized_config_hash",
    "model_hash_from_file", "sample_key_from_hashes",
]

EXCLUDE_CFG_KEYS = {
    "paths","dataset_root","local_root","output_dir","cache_dir","runs_root","tmp_dir","artifacts_dir",
    "storage","s3","endpoint","access_key","secret_key",
}

def sha256_file(p: str | Path, chunk: int = 1 << 20) -> str:
    p = Path(p)
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            buf = f.read(chunk)
            if not buf: break
            h.update(buf)
    return h.hexdigest()

def normalized_config_hash(d: Mapping[str, Any] | dict) -> str:
    def _clean(o):
        if isinstance(o, dict):
            return {k: _clean(v) for k, v in sorted(o.items()) if k not in EXCLUDE_CFG_KEYS}
        if isinstance(o, list): return [_clean(v) for v in o]
        return o
    cleaned = _clean(d)
    s = json.dumps(cleaned, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()

def model_hash_from_file(weights: str | Path | None) -> str:
    return "noweights" if not weights else sha256_file(weights)

def sample_key_from_hashes(content_hash: str, model_hash: str, config_hash: str) -> str:
    raw = f"{content_hash}|{model_hash}|{config_hash}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()
