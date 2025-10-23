"""
Incremental evaluation hashing utilities.

This module provides stable, reproducible signatures for:
- Files (path + mtime + size) with a deterministic fallback when missing.
- Arbitrary Python dicts (JSON-serialized with sorted keys).
- Model weights files (or a constant marker when absent).
- Per-sample compound keys that combine file, model, and config signatures.

Use these helpers to implement incremental evaluation:
if a sample's compound key hasn't changed since the last run, you can skip
re-computing its predictions/metrics.

Python ≥3.10.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping
import hashlib
import json


__all__ = ["file_sig", "dict_sig", "model_sig", "sample_key"]


def file_sig(p: str | Path) -> str:
    """
    Build a quick signature for a file: absolute path + last modified time + size.

    The path is resolved (expanduser + resolve), ensuring a canonical absolute path.
    If the file is missing, a deterministic "missing" signature is returned so that
    the run does not crash while still changing the signature in a predictable way.

    Args:
        p: Filesystem path.

    Returns:
        A string: "<abs_posix_path>|<mtime>|<size>".
        For missing files: "<abs_posix_path>|missing|0".

    Examples
    --------
    >>> sig = file_sig("some/nonexistent/file.jpg")
    >>> sig.endswith("|missing|0")
    True
    """
    path = Path(p).expanduser().resolve()
    try:
        st = path.stat()
        return f"{path.as_posix()}|{int(st.st_mtime)}|{st.st_size}"
    except FileNotFoundError:
        return f"{path.as_posix()}|missing|0"


def dict_sig(d: Mapping[str, Any] | dict) -> str:
    """
    Compute a stable SHA1 hash for a Python dict (e.g., an AppConfig snapshot).

    Implementation details:
      - The dict is serialized to JSON with `sort_keys=True` to ensure key order
        does not affect the result.
      - `ensure_ascii=False` preserves Unicode while producing a deterministic byte
        sequence.
      - Non-JSON-native types are stringified via `default=str`.

    Args:
        d: A JSON-serializable mapping.

    Returns:
        A hex SHA1 digest string.

    Examples
    --------
    >>> dict_sig({"a": 1, "b": 2}) == dict_sig({"b": 2, "a": 1})
    True
    """
    s = json.dumps(d, sort_keys=True, ensure_ascii=False, default=str, separators=(",", ":"))
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def model_sig(weights: str | Path | None) -> str:
    """
    Produce a signature for a model weights file.

    If no weights path is provided (None or empty), returns the constant marker
    'noweights'. Otherwise, defers to `file_sig(weights)`.

    Args:
        weights: Path to the model weights file (or None).

    Returns:
        A string signature.

    Examples
    --------
    >>> model_sig(None)
    'noweights'
    """
    if not weights:
        return "noweights"
    return file_sig(Path(weights))


def sample_key(img_path: str | Path, model_signature: str, config_signature: str) -> str:
    """
    Build a stable per-sample key by combining:
      - the file signature of the input image,
      - the model signature,
      - the configuration signature.

    The triplet is concatenated with '|' and hashed via SHA1 to produce a short,
    storage-friendly key.

    Args:
        img_path: Path to the input image file.
        model_signature: Output of `model_sig(...)` (or any model hash).
        config_signature: Output of `dict_sig(config_dict)` (or any config hash).

    Returns:
        Hex SHA1 digest string that uniquely identifies the sample+model+config.

    Examples
    --------
    >>> ms = "model123"
    >>> cs = dict_sig({"param": 42})
    >>> key1 = sample_key("some/nonexistent.jpg", ms, cs)
    >>> key2 = sample_key("some/nonexistent.jpg", ms, cs)
    >>> key1 == key2
    True
    """
    raw = f"{file_sig(img_path)}|{model_signature}|{config_signature}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()
