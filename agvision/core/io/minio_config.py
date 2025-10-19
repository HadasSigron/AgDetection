"""
MinIO configuration loader from environment variables.

This module centralizes all connection settings for a local MinIO
deployment (S3-compatible). It lets you switch endpoints/credentials
via `.env` without touching the code.
"""
from __future__ import annotations
from dataclasses import dataclass
import os

def _env_bool(name: str, default: bool) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return v.strip().lower() in {"1", "true", "yes", "y", "on"}

@dataclass(frozen=True)
class MinioConfig:
    endpoint: str
    access_key: str
    secret_key: str
    secure: bool
    region: str
    bucket_models: str
    bucket_datasets: str
    bucket_artifacts: str
    bucket_metrics: str

def load_minio_config() -> MinioConfig:
    """
    Read settings from environment. Defaults match the local docker-compose.
    """
    return MinioConfig(
        endpoint=os.getenv("S3_ENDPOINT", "http://localhost:9000"),
        access_key=os.getenv("S3_ACCESS_KEY", "minioadmin"),
        secret_key=os.getenv("S3_SECRET_KEY", "Agdetection_Team"),
        secure=_env_bool("S3_SECURE", False),
        region=os.getenv("S3_REGION", "us-east-1"),
        bucket_models=os.getenv("S3_BUCKET_MODELS", "models"),
        bucket_datasets=os.getenv("S3_BUCKET_DATASETS", "datasets"),
        bucket_artifacts=os.getenv("S3_BUCKET_ARTIFACTS", "artifacts"),
        bucket_metrics=os.getenv("S3_BUCKET_METRICS", "metrics"),
    )
