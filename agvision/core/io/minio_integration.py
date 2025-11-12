"""
High-level MinIO integration used by workers/runners.

Provided:
- resolve_remote_to_local_root(remote: dict, cache_dir: Path) -> str
  (Dataset helper; unchanged behavior: mirrors prefix or downloads/extracts ZIP.)

- ensure_model_registered_once(local_weights: Path, name_hint: str) -> str
  (One-time model registration: upload if missing. Key contains a short SHA.)

- upload_run_artifacts(run_dir: Path, context: dict[str,str]) -> None
  (Upload all run outputs to MinIO under a structured prefix.)

Environment variables (decoupled from benchmark YAML):

# Model registration (upload once if missing)
MODEL_REGISTER_ENABLED=true|false
MODEL_REGISTER_BUCKET=models
MODEL_REGISTER_PREFIX=registry/plantdoc

# Artifacts upload (after each run)
ARTIFACTS_UPLOAD_ENABLED=true|false
ARTIFACTS_BUCKET=artifacts
ARTIFACTS_PREFIX=agvision
"""

from __future__ import annotations
from pathlib import Path
from typing import Dict
import os
import shutil
import zipfile
import hashlib

from .minio_service import (
    download_object,
    mirror_prefix,
    ensure_bucket_exists,
    object_exists,
    upload_object,
    upload_dir_recursive,
)


# ------------------------------- Dataset helper -------------------------------

def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)

def _clean_dir(p: Path) -> None:
    if not p.exists():
        return
    for child in list(p.iterdir()):
        shutil.rmtree(child, ignore_errors=True) if child.is_dir() else child.unlink(missing_ok=True)

def _extract_zip(zip_path: Path, target_dir: Path) -> Path:
    """
    Extract zip into target_dir (cleaning it first). If the archive contains a single
    top-level folder, return that folder; otherwise return target_dir.
    """
    _ensure_dir(target_dir)
    _clean_dir(target_dir)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target_dir)

    items = list(target_dir.iterdir())
    dirs = [p for p in items if p.is_dir()]
    if len(dirs) == 1 and all(not p.is_file() for p in items):
        return dirs[0]
    return target_dir

def _name_from_prefix(prefix: str) -> str:
    # e.g., "PlantDoc-Classification/v1/PlantDoc-Dataset" -> "PlantDoc-Dataset"
    return Path(prefix.rstrip("/")).name

def resolve_remote_to_local_root(remote: Dict[str, str], cache_dir: Path) -> str:
    """
    Resolve a dict-style 'remote' into a local dataset root directory.
    - If remote contains 'prefix': mirror the folder tree into cache/extracted/<name>/
    - Else if it contains 'key' (ZIP): download to cache/files/, extract to cache/extracted/<name>/
    """
    bucket = remote.get("bucket")
    prefix = remote.get("prefix")
    key    = remote.get("key")

    if not bucket:
        raise ValueError("remote['bucket'] is required")

    cache_dir = Path(cache_dir).expanduser().resolve()
    files_dir = cache_dir / "files"
    extr_dir  = cache_dir / "extracted"
    _ensure_dir(files_dir)
    _ensure_dir(extr_dir)

    if prefix:
        name = _name_from_prefix(prefix)
        target_root = extr_dir / name
        _ensure_dir(target_root)
        mirror_prefix(bucket, prefix, target_root, skip_existing=True)
        return target_root.as_posix()

    if key:
        zip_path = files_dir / Path(key).name
        download_object(bucket, key, zip_path)
        name = Path(key).with_suffix("").name
        target_root = extr_dir / name
        root = _extract_zip(zip_path, target_root)
        return root.as_posix()

    raise ValueError("remote must contain either 'prefix' (folder) or 'key' (zip).")


# ------------------------ Model & artifacts high-level -------------------------

def _sha256_short(p: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute a short SHA256 (first 16 hex chars) for content-addressed keys."""
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()[:16]


def ensure_model_registered_once(local_weights: Path, name_hint: str) -> str:
    """
    Upload the model to MinIO if it's not already registered.

    Key structure:
        <MODEL_REGISTER_PREFIX>/<name_hint>/<sha16>/<filename>

    Returns the S3 key (string). If registration is disabled or misconfigured,
    returns an empty string.
    """
    enabled = os.getenv("MODEL_REGISTER_ENABLED", "false").lower() == "true"
    bucket  = os.getenv("MODEL_REGISTER_BUCKET")
    prefix  = os.getenv("MODEL_REGISTER_PREFIX")

    if not enabled or not bucket or not prefix:
        return ""

    local_weights = Path(local_weights).expanduser().resolve()
    if not local_weights.exists():
        raise FileNotFoundError(f"Local model weights not found: {local_weights}")

    sha = _sha256_short(local_weights)
    filename = local_weights.name
    key = f"{prefix.rstrip('/')}/{name_hint}/{sha}/{filename}"

    ensure_bucket_exists(bucket)
    if not object_exists(bucket, key):
        upload_object(bucket, key, local_weights)
    return key


def upload_run_artifacts(run_dir: Path, context: Dict[str, str]) -> str:
    """
    Upload all files from a local run directory to MinIO, under:
        <ARTIFACTS_PREFIX>/<task>/<domain>/<benchmark>/<timestamp>/

    Returns the final destination prefix used. If disabled/misconfigured, returns "".
    """
    enabled = os.getenv("ARTIFACTS_UPLOAD_ENABLED", "false").lower() == "true"
    bucket  = os.getenv("ARTIFACTS_BUCKET")
    base    = os.getenv("ARTIFACTS_PREFIX")

    if not enabled or not bucket or not base:
        return ""

    parts = [base.rstrip("/")]
    for k in ("task", "domain", "benchmark", "timestamp"):
        v = context.get(k)
        if v:
            parts.append(v)
    dst_prefix = "/".join(parts)

    upload_dir_recursive(bucket, dst_prefix, Path(run_dir))
    return dst_prefix
