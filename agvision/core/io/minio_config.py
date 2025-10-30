# core/io/minio_config.py
from dataclasses import dataclass
import os

@dataclass
class S3Config:
    access_key: str
    secret_key: str
    endpoint: str
    region: str
    secure: bool

def _as_bool(x: str | None) -> bool:
    return str(x or "").strip().lower() in {"1","true","yes","y","on"}

def get_s3_config() -> S3Config:
    return S3Config(
        access_key=os.getenv("S3_ACCESS_KEY", "minioadmin"),
        secret_key=os.getenv("S3_SECRET_KEY", "minioadmin"),
        endpoint=os.getenv("S3_ENDPOINT", "http://localhost:9000"),
        region=os.getenv("S3_REGION", "us-east-1"),
        secure=_as_bool(os.getenv("S3_SECURE", "false")),
    )
