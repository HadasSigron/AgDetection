"""
Minimal MinIO/S3 configuration (ENV-driven).

Environment variables:
- S3_ENDPOINT (e.g., http://localhost:9000)
- S3_ACCESS_KEY
- S3_SECRET_KEY
- S3_SECURE (true/false)
- S3_REGION (optional)
"""

from __future__ import annotations
import os
from dataclasses import dataclass

@dataclass(frozen=True)
class S3Config:
    endpoint: str
    access_key: str
    secret_key: str
    secure: bool
    region: str | None

def get_s3_config() -> S3Config:
    return S3Config(
        endpoint=os.getenv("S3_ENDPOINT", "http://localhost:9000"),
        access_key=os.getenv("S3_ACCESS_KEY", "minioadmin"),
        secret_key=os.getenv("S3_SECRET_KEY", "Agdetection_Team"),
        secure=os.getenv("S3_SECURE", "false").lower() == "true",
        region=os.getenv("S3_REGION") or None,
    )
