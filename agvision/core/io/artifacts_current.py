# core/io/artifacts_current.py
"""
List and download helpers for the *current* run artifacts/metrics.
This module uses your existing storage_service functions only.

Conventions:
  artifacts/{run_id}/...
  metrics/{run_id}/...

ENV:
  ARTIFACTS_BUCKET (default: "artifacts")
  METRICS_BUCKET   (default: "metrics")
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Tuple

try:
    from agvision.core.io.storage_service import list_objects, download_file  # type: ignore
except Exception:
    from agvision.core.io.storage_service import list_objects, download_file  # type: ignore


def _artifacts_prefix(run_id: str) -> str:
    return f"artifacts/{run_id}/"


def _metrics_prefix(run_id: str) -> str:
    return f"metrics/{run_id}/"


def list_all_keys_for_run(run_id: str, include_metrics: bool = True) -> List[Tuple[str, str]]:
    """
    Return a list of (bucket, key) for all objects that belong to this run.
    """
    if not run_id:
        return []
    bkt_art = os.getenv("ARTIFACTS_BUCKET", "artifacts")
    bkt_met = os.getenv("METRICS_BUCKET", "metrics")

    keys: List[Tuple[str, str]] = []
    for k in (list_objects(bkt_art, _artifacts_prefix(run_id)) or []):
        keys.append((bkt_art, k))
    if include_metrics:
        for k in (list_objects(bkt_met, _metrics_prefix(run_id)) or []):
            keys.append((bkt_met, k))
    return keys


def download_all_for_run(run_id: str, dest_dir: Path, preserve_structure: bool = True) -> int:
    """
    Download all artifacts (+ metrics) for run_id into dest_dir.
    Returns number of downloaded files (skipping existing when applicable).
    """
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for bucket, key in list_all_keys_for_run(run_id, include_metrics=True):
        target = (dest_dir / key) if preserve_structure else (dest_dir / Path(key).name)
        target.parent.mkdir(parents=True, exist_ok=True)
        download_file(bucket, key, target, skip_if_exists=True)
        n += 1
    return n
