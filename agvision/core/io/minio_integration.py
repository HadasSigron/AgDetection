"""
High-level MinIO helpers for runners:
- Ensure local presence of model/dataset by downloading from MinIO.
- Extract datasets (zip) to a normalized local root.
- Inspect existing artifacts to compute resume point (last batch).

Key conventions:
    models/{model_name}/{version}/model.onnx
    datasets/{dataset_name}/{version}/dataset.zip
    artifacts/{run_id}/{batch_id}/overlay_{image_id}.png
    metrics/{run_id}/metrics.json
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import zipfile

from .minio_config import load_minio_config
from .minio_service import MinioService

DEFAULT_CACHE = Path.home() / ".cache" / "agvision"

@dataclass(frozen=True)
class ModelSpec:
    name: str
    version: str
    filename: str = "model.onnx"

@dataclass(frozen=True)
class DatasetSpec:
    name: str
    version: str
    filename: str = "dataset.zip"

def _svc() -> MinioService:
    return MinioService(load_minio_config())

def ensure_local_model(spec: ModelSpec, cache_dir: Path = DEFAULT_CACHE) -> Path:
    """
    Download model to local cache if missing; return local path.
    """
    cfg = load_minio_config()
    svc = _svc()
    local = (cache_dir / "models" / spec.name / spec.version / spec.filename)
    key   = f"{spec.name}/{spec.version}/{spec.filename}"
    svc.download_file(cfg.bucket_models, key, local, skip_if_exists=True)
    return local

def ensure_local_dataset(spec: DatasetSpec, dest_root: Path, cache_dir: Path = DEFAULT_CACHE) -> Path:
    """
    Download dataset.zip to cache and extract to dest_root/<name>/<version>.
    Return extracted directory path.
    """
    cfg = load_minio_config()
    svc = _svc()
    zip_path = (cache_dir / "datasets" / spec.name / spec.version / spec.filename)
    key      = f"{spec.name}/{spec.version}/{spec.filename}"
    svc.download_file(cfg.bucket_datasets, key, zip_path, skip_if_exists=True)

    out_dir = dest_root / spec.name / spec.version
    if not out_dir.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(str(zip_path), "r") as zf:
            zf.extractall(str(out_dir))
    return out_dir

def resume_find_last_batch(run_id: str) -> Optional[int]:
    """
    Scan MinIO for existing artifacts and return the highest completed batch id.
    """
    cfg = load_minio_config()
    svc = _svc()
    prefix = f"{run_id}/"
    keys = svc.list_objects(cfg.bucket_artifacts, prefix)
    last = -1
    for k in keys:
        parts = k.strip("/").split("/")
        # expected: <run_id>/<batch_id>/overlay_*.png  inside the 'artifacts' bucket
        if len(parts) >= 3 and parts[0] == run_id:          
            try:
                b = int(parts[1])
                last = max(last, b)
            except ValueError:
                continue
    return last if last >= 0 else None
